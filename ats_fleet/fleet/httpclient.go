package fleet

// The HTTP side of ats_service: one shared client (Go's transport already does
// what the Python file spends a hundred lines making requests do -- one TLS
// context, pooled connections, environment read once), the User-Agent pool,
// and the response shape the scrapers read.

import (
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"errors"
	"io"
	"math/rand/v2"
	"mime"
	"net"
	"net/http"
	"net/http/cookiejar"
	"os"
	"strings"
	"time"

	"golang.org/x/text/encoding/charmap"
	"golang.org/x/text/encoding/htmlindex"
)

// RequestTimeout is ats_service.REQUEST_TIMEOUT: connect and per-read, as
// requests' timeout= means. maxBody bounds a single response.
const (
	RequestTimeout = 30 * time.Second
	maxBody        = 64 << 20
)

var userAgents = []string{
	"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/144.0.0.0 Safari/537.36",
	"Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/144.0.0.0 Safari/537.36",
	"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/144.0.0.0 Safari/537.36",
	"Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:147.0) Gecko/20100101 Firefox/147.0",
	"Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:147.0) Gecko/20100101 Firefox/147.0",
	"Mozilla/5.0 (X11; Linux x86_64; rv:147.0) Gecko/20100101 Firefox/147.0",
	"Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Safari/605.1.15",
	"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/144.0.0.0 Safari/537.36 Edg/144.0.0.0",
}

func randomUA() string { return userAgents[rand.IntN(len(userAgents))] }

// MakeHeaders is ats_service._make_headers.
func MakeHeaders(extra ...map[string]string) map[string]string {
	h := map[string]string{"User-Agent": randomUA(), "Accept": "application/json"}
	for _, e := range extra {
		for k, v := range e {
			h[k] = v
		}
	}
	return h
}

// RetryBackoff is net_util.retry_backoff_delay.
func RetryBackoff(attempt int) time.Duration {
	secs := float64(int(1)<<attempt) + 0.5 + rand.Float64()
	return time.Duration(secs * float64(time.Second))
}

// Response is what the scrapers read off a fetch.
type Response struct {
	Status     int
	Header     http.Header
	Body       []byte
	FinalURL   string
	Redirected bool
}

// Text decodes the body the way requests' Response.text does: the charset
// from Content-Type; ISO-8859-1 for a text/* type that names none (RFC 2616,
// which requests follows); otherwise UTF-8 (requests would guess with
// charset_normalizer -- UTF-8 is what that guess lands on for these boards).
func (r *Response) Text() string {
	ct := r.Header.Get("Content-Type")
	charset := ""
	mediatype := ""
	if ct != "" {
		mt, params, err := mime.ParseMediaType(ct)
		if err == nil {
			mediatype = mt
			charset = strings.Trim(params["charset"], `'"`)
		} else {
			mediatype = strings.ToLower(strings.TrimSpace(strings.SplitN(ct, ";", 2)[0]))
		}
	}
	if charset == "" && strings.HasPrefix(mediatype, "text/") {
		out, _ := charmap.ISO8859_1.NewDecoder().Bytes(r.Body)
		return string(out)
	}
	if charset != "" && !strings.EqualFold(charset, "utf-8") && !strings.EqualFold(charset, "utf8") {
		if enc, err := htmlindex.Get(charset); err == nil {
			if out, err := enc.NewDecoder().Bytes(r.Body); err == nil {
				return string(out)
			}
		}
	}
	return strings.ToValidUTF8(string(r.Body), "�")
}

// JSON is requests' Response.json(), with numbers kept exact.
func (r *Response) JSON() (any, error) {
	body := bytes.TrimPrefix(r.Body, []byte("\xef\xbb\xbf"))
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	// Trailing garbage is an error to json.loads.
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, errors.New("extra data")
	}
	return v, nil
}

// Client wraps one shared transport for the whole fan-out.
type Client struct{ hc *http.Client }

func NewClient() *Client {
	tlsCfg := &tls.Config{}
	if bundle := firstEnv("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"); bundle != "" {
		if pem, err := os.ReadFile(bundle); err == nil {
			pool := x509.NewCertPool()
			if pool.AppendCertsFromPEM(pem) {
				tlsCfg.RootCAs = pool
			}
		}
	}
	dialer := &net.Dialer{Timeout: RequestTimeout, KeepAlive: 30 * time.Second}
	tr := &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		DialContext:           dialer.DialContext,
		TLSClientConfig:       tlsCfg,
		TLSHandshakeTimeout:   RequestTimeout,
		ResponseHeaderTimeout: RequestTimeout,
		// requests speaks HTTP/1.1 only. Keeping Go on 1.1 keeps the request
		// shape vendors already accept from this address.
		ForceAttemptHTTP2: false,
		TLSNextProto:      map[string]func(string, *tls.Conn) http.RoundTripper{},
		MaxIdleConns:      256,
		// Python keeps two connections per host per worker; most hosts here
		// are one per company, so idle connections are kept short and few.
		MaxIdleConnsPerHost: 2,
		IdleConnTimeout:     15 * time.Second,
	}
	jar, _ := cookiejar.New(nil) // nil options never fail
	return &Client{hc: &http.Client{
		Transport: tr,
		Jar:       jar, // one run's cookies, as Python's Session keeps them
		// requests follows up to 30 redirects.
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 30 {
				return errors.New("too many redirects")
			}
			return nil
		},
	}}
}

func firstEnv(names ...string) string {
	for _, n := range names {
		if v := os.Getenv(n); v != "" {
			return v
		}
	}
	return ""
}

// Do performs one request. body, when non-nil, is sent as JSON (POST).
func (c *Client) Do(ctx context.Context, method, url string, headers map[string]string, body any) (*Response, error) {
	var rd io.Reader
	if body != nil {
		buf, err := json.Marshal(body)
		if err != nil {
			return nil, err
		}
		rd = bytes.NewReader(buf)
	}
	// A whole-request ceiling on top of the per-phase timeouts, so a body that
	// trickles forever cannot hold a worker: requests' per-read timeout would
	// end such a read sooner, never later.
	ctx, cancel := context.WithTimeout(ctx, 4*RequestTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, method, url, rd)
	if err != nil {
		return nil, err
	}
	// requests' defaults. Setting Accept-Encoding stops Go's own gzip handling,
	// so every coding goes through decodeBody.
	req.Header.Set("Accept-Encoding", AcceptEncoding)
	req.Header.Set("Connection", "keep-alive")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.hc.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxBody))
	if err != nil {
		return nil, err
	}
	data, err := decodeBody(raw, resp.Header.Get("Content-Encoding"))
	if err != nil {
		return nil, err
	}
	final := resp.Request.URL.String()
	return &Response{
		Status:     resp.StatusCode,
		Header:     resp.Header,
		Body:       data,
		FinalURL:   final,
		Redirected: final != req.URL.String() || resp.Request != req,
	}, nil
}

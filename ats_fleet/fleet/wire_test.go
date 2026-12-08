package fleet

import (
	"bytes"
	"compress/flate"
	"compress/gzip"
	"compress/zlib"
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/klauspost/compress/zstd"
)

func gz(b []byte) []byte {
	var buf bytes.Buffer
	w := gzip.NewWriter(&buf)
	w.Write(b)
	w.Close()
	return buf.Bytes()
}

func zl(b []byte) []byte {
	var buf bytes.Buffer
	w := zlib.NewWriter(&buf)
	w.Write(b)
	w.Close()
	return buf.Bytes()
}

func rawDeflate(b []byte) []byte {
	var buf bytes.Buffer
	w, _ := flate.NewWriter(&buf, flate.DefaultCompression)
	w.Write(b)
	w.Close()
	return buf.Bytes()
}

func zs(b []byte) []byte {
	enc, _ := zstd.NewWriter(nil)
	defer enc.Close()
	return enc.EncodeAll(b, nil)
}

func TestDecodeBodyLikeUrllib3(t *testing.T) {
	plain := []byte(`{"jobs":[{"title":"Engineer"}]}`)
	cases := []struct {
		name, coding string
		body         []byte
	}{
		{"none", "", plain},
		{"identity", "identity", plain},
		{"gzip", "gzip", gz(plain)},
		{"x-gzip", "X-Gzip", gz(plain)},
		{"deflate as zlib", "deflate", zl(plain)},
		{"deflate raw", "deflate", rawDeflate(plain)},
		{"zstd", "zstd", zs(plain)},
		{"chained, applied in reverse", "gzip, zstd", zs(gz(plain))},
		{"unknown coding left as is", "br", plain},
	}
	for _, c := range cases {
		got, err := decodeBody(c.body, c.coding)
		if err != nil || !bytes.Equal(got, plain) {
			t.Errorf("%s: got %q, %v", c.name, got, err)
		}
	}
	if _, err := decodeBody([]byte("not gzip"), "gzip"); err == nil {
		t.Error("a corrupt gzip body decoded; requests raises ContentDecodingError")
	}
}

// The request a board fetch puts on the wire, and a zstd answer read back.
func TestRequestHeadersAndCompressedAnswer(t *testing.T) {
	var got http.Header
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r.Header.Clone()
		http.SetCookie(w, &http.Cookie{Name: "__cf_bm", Value: "x"})
		w.Header().Set("Content-Encoding", "zstd")
		w.Write(zs([]byte(`{"ok":true}`)))
	}))
	defer srv.Close()
	c := NewClient()
	headers := MakeHeaders()
	resp, err := c.Do(context.Background(), "GET", srv.URL+"/boards/acme", headers, nil)
	if err != nil {
		t.Fatal(err)
	}
	if string(resp.Body) != `{"ok":true}` {
		t.Fatalf("body %q", resp.Body)
	}
	want := map[string]string{"Accept-Encoding": "gzip, deflate, zstd", "Accept": "application/json",
		"Connection": "keep-alive", "User-Agent": headers["User-Agent"]}
	for k, v := range want {
		if got.Get(k) != v {
			t.Errorf("%s = %q, want %q", k, got.Get(k), v)
		}
	}
	if got.Get("Cookie") != "" {
		t.Errorf("first request sent a cookie: %q", got.Get("Cookie"))
	}
	if _, err := c.Do(context.Background(), "GET", srv.URL+"/boards/acme/2", MakeHeaders(), nil); err != nil {
		t.Fatal(err)
	}
	if got.Get("Cookie") != "__cf_bm=x" {
		t.Errorf("the site's cookie was not sent back: %q", got.Get("Cookie"))
	}
}

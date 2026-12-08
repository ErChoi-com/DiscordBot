package fleet

import (
	"bytes"
	"compress/flate"
	"compress/gzip"
	"compress/zlib"
	"io"
	"strings"

	"github.com/klauspost/compress/zstd"
)

// AcceptEncoding is what urllib3 sends on Python 3.14 (stdlib zstd, no
// brotli); tests/test_ats_fleet_go.py checks it against requests.
const AcceptEncoding = "gzip, deflate, zstd"

// decodeBody undoes Content-Encoding as urllib3 does: codings in reverse,
// deflate as zlib else raw, unknown codings left alone, a bad body an error.
func decodeBody(b []byte, contentEncoding string) ([]byte, error) {
	codings := strings.Split(strings.ToLower(contentEncoding), ",")
	for i := len(codings) - 1; i >= 0 && len(b) > 0; i-- {
		var r io.Reader
		var err error
		switch strings.TrimSpace(codings[i]) {
		case "gzip", "x-gzip":
			r, err = gzip.NewReader(bytes.NewReader(b))
		case "deflate":
			if r, err = zlib.NewReader(bytes.NewReader(b)); err != nil {
				r, err = flate.NewReader(bytes.NewReader(b)), nil
			}
		case "zstd":
			var d *zstd.Decoder
			if d, err = zstd.NewReader(bytes.NewReader(b), zstd.WithDecoderConcurrency(1)); err == nil {
				defer d.Close()
				r = d
			}
		default:
			continue
		}
		if err == nil {
			b, err = io.ReadAll(io.LimitReader(r, maxBody))
		}
		if err != nil {
			return nil, err
		}
	}
	return b, nil
}

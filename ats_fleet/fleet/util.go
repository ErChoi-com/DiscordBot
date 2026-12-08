package fleet

import (
	"os"
	"strings"
)

func trimSpace(s string) string { return strings.TrimFunc(s, pyIsSpace) }

func containsFold(s, sub string) bool {
	return strings.Contains(strings.ToLower(s), strings.ToLower(sub))
}

func fileExists(p string) bool {
	info, err := os.Stat(p)
	return err == nil && !info.IsDir()
}

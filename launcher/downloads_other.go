//go:build !windows

package main

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
)

// downloadsDir is the user's Downloads folder.
func downloadsDir() (string, error) {
	h, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	if runtime.GOOS != "darwin" {
		if out, err := exec.Command("xdg-user-dir", "DOWNLOAD").Output(); err == nil {
			// without a setting it answers with the home folder itself
			if d := strings.TrimSpace(string(out)); d != "" && filepath.Clean(d) != filepath.Clean(h) && isDir(d) {
				return d, nil
			}
		}
	}
	if d := filepath.Join(h, "Downloads"); isDir(d) {
		return d, nil
	}
	return "", errors.New("no Downloads folder")
}

func isDir(p string) bool { st, err := os.Stat(p); return err == nil && st.IsDir() }

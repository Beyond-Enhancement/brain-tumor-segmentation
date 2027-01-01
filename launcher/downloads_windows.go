//go:build windows

package main

import (
	"errors"
	"os"
	"path/filepath"
	"syscall"
	"unsafe"
)

var (
	shell32Files             = syscall.NewLazyDLL("shell32.dll")
	procSHGetKnownFolderPath = shell32Files.NewProc("SHGetKnownFolderPath")
	folderidDownloads        = &guid{0x374DE290, 0x123F, 0x4565, [8]byte{0x91, 0x64, 0x39, 0xC4, 0x92, 0x5E, 0x46, 0x7B}}
)

// downloadsDir is the user's Downloads folder, also when it was moved to another place.
func downloadsDir() (string, error) {
	if procSHGetKnownFolderPath.Find() == nil {
		var psz uintptr
		hr, _, _ := procSHGetKnownFolderPath.Call(uintptr(unsafe.Pointer(folderidDownloads)), 0, 0, uintptr(unsafe.Pointer(&psz)))
		if psz != 0 {
			defer procCoTaskMemFree.Call(psz)
		}
		if uint32(hr) == 0 && psz != 0 {
			if d := utf16PtrToString(psz); isDir(d) {
				return d, nil
			}
		}
	}
	if h, err := os.UserHomeDir(); err == nil {
		if d := filepath.Join(h, "Downloads"); isDir(d) {
			return d, nil
		}
	}
	return "", errors.New("no Downloads folder")
}

func isDir(p string) bool { st, err := os.Stat(p); return err == nil && st.IsDir() }

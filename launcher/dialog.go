package main

// Shared parts of the folder dialogs (pick_*.go, as in RANOmeter) and of files.go.

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"path/filepath"
	"strings"
	"sync/atomic"
)

var (
	errPickCancelled   = errors.New("cancelled")
	errPickUnavailable = errors.New("no folder dialog on this computer")

	// pickCtx ends any open folder dialog (a helper program on macOS and Linux) when the program exits.
	pickCtx, pickCancel = context.WithCancel(context.Background())

	// browserPID is the process id of the browser started for the window (0 if not known).
	browserPID atomic.Int64
)

// sameOrigin accepts only requests made by the workbench's own page.
func sameOrigin(r *http.Request, needOrigin bool) bool {
	if s := r.Header.Get("Sec-Fetch-Site"); s != "" && s != "same-origin" {
		return false
	}
	o := r.Header.Get("Origin")
	if o == "" {
		return !needOrigin
	}
	return o == "http://"+r.Host
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	b, _ := json.Marshal(v)
	w.Write(b)
}

func folderName(dir string) string {
	n := filepath.Base(dir)
	if n == "" || n == "." || n == string(filepath.Separator) || strings.HasSuffix(n, ":\\") || strings.HasSuffix(n, ":") {
		return "folder"
	}
	return n
}

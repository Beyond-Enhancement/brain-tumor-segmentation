package main

// Keeps the computer from going to sleep while a batch runs. The page asks for it every minute; it ends
// three minutes after the last request, so a closed or crashed window never keeps the computer
// awake. The screen may still switch off. Keep this file identical in RANOmeter and the
// Segmentation Workbench.

import (
	"net/http"
	"sync"
	"time"
)

const (
	awakePath = "/__bts/awake"
	awakeFor  = 3 * time.Minute
)

var awake struct {
	sync.Mutex
	until time.Time
	on    bool
}

// serveAwake: POST keeps the computer awake for the next three minutes; DELETE ends it.
func serveAwake(w http.ResponseWriter, r *http.Request) {
	if !sameOrigin(r, true) || (r.Method != http.MethodPost && r.Method != http.MethodDelete) {
		http.Error(w, "forbidden", http.StatusForbidden)
		return
	}
	awake.Lock()
	defer awake.Unlock()
	if r.Method == http.MethodDelete {
		awake.until = time.Time{}
	} else {
		awake.until = time.Now().Add(awakeFor)
		if !awake.on {
			awake.on = true
			go stayAwake(awakeWanted)
		}
	}
	writeJSON(w, 200, map[string]any{"ok": true})
}

// awakeWanted says whether to go on; once it has answered no, a new request starts again.
func awakeWanted() bool {
	awake.Lock()
	defer awake.Unlock()
	if time.Now().Before(awake.until) {
		return true
	}
	awake.on = false
	return false
}

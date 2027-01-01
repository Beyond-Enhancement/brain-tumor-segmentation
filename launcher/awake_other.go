//go:build !windows

package main

import (
	"context"
	"os/exec"
	"runtime"
	"time"
)

// stayAwake blocks idle sleep while wanted() is true: caffeinate (part of macOS) or systemd-inhibit
// (Linux), a helper that ends with this program at the latest.
func stayAwake(wanted func() bool) {
	ctx, stop := context.WithCancel(pickCtx)
	defer stop()
	name, args := "systemd-inhibit", []string{"--what=idle:sleep", "--who=" + appName, "--why=Batch running", "sleep", "86400"}
	if runtime.GOOS == "darwin" {
		name, args = "caffeinate", []string{"-i"}
	}
	if p, err := exec.LookPath(name); err == nil {
		cmd := exec.CommandContext(ctx, p, args...)
		if cmd.Start() == nil {
			defer func() { stop(); _ = cmd.Wait() }()
		}
	}
	for wanted() {
		time.Sleep(10 * time.Second)
	}
}

//go:build !windows && !darwin

package main

import (
	"errors"
	"os"
	"os/exec"
	"strings"
)

// Linux and others: zenity (GNOME) or kdialog (KDE). Without either, the page uses the
// browser's own folder chooser.
func pickerAvailable() bool {
	if os.Getenv("DISPLAY") == "" && os.Getenv("WAYLAND_DISPLAY") == "" {
		return false
	}
	for _, p := range []string{"zenity", "kdialog"} {
		if _, err := exec.LookPath(p); err == nil {
			return true
		}
	}
	return false
}

func pickFolderNative(title, start string) (string, error) {
	var cmd *exec.Cmd
	if p, err := exec.LookPath("zenity"); err == nil {
		args := []string{"--file-selection", "--directory", "--title=" + title}
		if start != "" {
			args = append(args, "--filename="+strings.TrimRight(start, "/")+"/")
		}
		cmd = exec.CommandContext(pickCtx, p, args...)
	} else if p, err := exec.LookPath("kdialog"); err == nil {
		if start == "" {
			start, _ = os.UserHomeDir()
		}
		cmd = exec.CommandContext(pickCtx, p, "--title", title, "--getexistingdirectory", start)
	} else {
		return "", errPickUnavailable
	}
	out, err := cmd.Output()
	var ee *exec.ExitError
	if errors.As(err, &ee) && ee.ExitCode() == 1 {
		return "", errPickCancelled
	}
	if err != nil {
		return "", err
	}
	dir := strings.TrimRight(string(out), "\r\n")
	if dir == "" {
		return "", errPickCancelled
	}
	return dir, nil
}

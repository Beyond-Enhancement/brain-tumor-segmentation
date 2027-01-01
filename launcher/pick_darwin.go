//go:build darwin

package main

import (
	"errors"
	"os/exec"
	"strings"
)

// macOS: the standard folder dialog through osascript (part of macOS).
func pickerAvailable() bool {
	_, err := exec.LookPath("osascript")
	return err == nil
}

func pickFolderNative(title, start string) (string, error) {
	q := func(s string) string { return `"` + strings.NewReplacer(`\`, `\\`, `"`, `\"`).Replace(s) + `"` }
	choose := "set f to choose folder with prompt " + q(title)
	if start != "" {
		choose += " default location (POSIX file " + q(start) + ")"
	}
	cmd := exec.CommandContext(pickCtx, "osascript",
		"-e", "tell current application",
		"-e", "activate",
		"-e", choose,
		"-e", "end tell",
		"-e", "POSIX path of f")
	var stderr strings.Builder
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		var ee *exec.ExitError
		if strings.Contains(stderr.String(), "-128") || (errors.As(err, &ee) && strings.Contains(strings.ToLower(stderr.String()), "cancel")) {
			return "", errPickCancelled
		}
		if msg := strings.TrimSpace(stderr.String()); msg != "" {
			return "", errors.New(msg)
		}
		return "", err
	}
	dir := strings.TrimRight(string(out), "\r\n")
	if dir == "" {
		return "", errPickCancelled
	}
	return dir, nil
}

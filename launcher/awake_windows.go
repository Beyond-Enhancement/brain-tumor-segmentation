//go:build windows

package main

import (
	"runtime"
	"syscall"
	"time"
)

const (
	esContinuous     = 0x80000000
	esSystemRequired = 0x00000001
)

// stayAwake blocks idle sleep while wanted() is true. The request belongs to the thread that made
// it, so the same thread holds it and takes it back.
func stayAwake(wanted func() bool) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	set := syscall.NewLazyDLL("kernel32.dll").NewProc("SetThreadExecutionState")
	ok := set.Find() == nil
	for wanted() {
		if ok {
			set.Call(esContinuous | esSystemRequired)
		}
		time.Sleep(10 * time.Second)
	}
	if ok {
		set.Call(esContinuous)
	}
}

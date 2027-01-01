//go:build windows

package main

import (
	"errors"
	"fmt"
	"runtime"
	"strings"
	"syscall"
	"unsafe"
)

// Windows: the standard folder dialog (IFileOpenDialog with FOS_PICKFOLDERS), owned by
// the program's window so it opens in front of it and keeps the window waiting until it closes.

var (
	ole32                = syscall.NewLazyDLL("ole32.dll")
	procCoInitializeEx   = ole32.NewProc("CoInitializeEx")
	procCoUninitialize   = ole32.NewProc("CoUninitialize")
	procCoCreateInstance = ole32.NewProc("CoCreateInstance")
	procCoTaskMemFree    = ole32.NewProc("CoTaskMemFree")
	procEnumWindows      = user32.NewProc("EnumWindows")
	procGetWindowPID     = user32.NewProc("GetWindowThreadProcessId")
	procIsWindowVisible  = user32.NewProc("IsWindowVisible")
	procGetWindow        = user32.NewProc("GetWindow")
	procGetClassNameW    = user32.NewProc("GetClassNameW")
	procGetWindowTextW   = user32.NewProc("GetWindowTextW")
	procGetForegroundWnd = user32.NewProc("GetForegroundWindow")
	procSetForegroundWnd = user32.NewProc("SetForegroundWindow")
)

type guid struct {
	d1     uint32
	d2, d3 uint16
	d4     [8]byte
}

var (
	clsidFileOpenDialog = &guid{0xDC1C5A9C, 0xE88A, 0x4DDE, [8]byte{0xA5, 0xA1, 0x60, 0xF8, 0x2A, 0x20, 0xAE, 0xF7}}
	iidIFileOpenDialog  = &guid{0xD57C7288, 0xD4AD, 0x4768, [8]byte{0xBE, 0x02, 0x9D, 0x96, 0x95, 0x32, 0xD9, 0x60}}
	// The dialog remembers the last folder under this id, apart from other programs' dialogs.
	pickClientGuid = &guid{0x5C0F6B21, 0x3A7E, 0x4D59, [8]byte{0x9B, 0x2E, 0x52, 0x41, 0x4E, 0x4F, 0x6D, 0x31}}
)

const (
	coinitApartmentThreaded = 0x2
	coinitDisableOle1DDE    = 0x4
	clsctxInprocServer      = 0x1
	fosNoChangeDir          = 0x8
	fosPickFolders          = 0x20
	fosForceFileSystem      = 0x40
	fosPathMustExist        = 0x800
	sigdnFileSysPath        = 0x80058000
	hrCancelled             = 0x800704C7 // HRESULT_FROM_WIN32(ERROR_CANCELLED)
	gwOwner                 = 4

	// vtable slots: IUnknown 0-2, IModalWindow::Show 3, IFileDialog 4-26
	vRelease        = 2
	vShow           = 3
	vSetOptions     = 9
	vGetOptions     = 10
	vSetTitle       = 17
	vGetResult      = 20
	vSetClientGuid  = 24
	vGetDisplayName = 5 // IShellItem
)

// method returns slot i of a COM object's vtable.
func method(obj uintptr, i int) uintptr {
	vtbl := *(*uintptr)(unsafe.Pointer(obj))
	return *(*uintptr)(unsafe.Pointer(vtbl + uintptr(i)*unsafe.Sizeof(uintptr(0))))
}

func pickerAvailable() bool { return procCoCreateInstance.Find() == nil }

func pickFolderNative(title, _ string) (string, error) {
	type result struct {
		dir string
		err error
	}
	ch := make(chan result, 1)
	go func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		d, e := pickFolderCOM(title)
		ch <- result{d, e}
	}()
	r := <-ch
	return r.dir, r.err
}

func pickFolderCOM(title string) (string, error) {
	if err := procCoCreateInstance.Find(); err != nil {
		return "", errPickUnavailable
	}
	hr, _, _ := procCoInitializeEx.Call(0, coinitApartmentThreaded|coinitDisableOle1DDE)
	if uint32(hr) == 0 || uint32(hr) == 1 {
		defer procCoUninitialize.Call()
	}
	var dlg uintptr
	hr, _, _ = procCoCreateInstance.Call(uintptr(unsafe.Pointer(clsidFileOpenDialog)), 0, clsctxInprocServer,
		uintptr(unsafe.Pointer(iidIFileOpenDialog)), uintptr(unsafe.Pointer(&dlg)))
	if uint32(hr) != 0 || dlg == 0 {
		return "", fmt.Errorf("CoCreateInstance 0x%08X", uint32(hr))
	}
	defer syscall.SyscallN(method(dlg, vRelease), dlg)

	var opts uint32
	syscall.SyscallN(method(dlg, vGetOptions), dlg, uintptr(unsafe.Pointer(&opts)))
	opts |= fosPickFolders | fosForceFileSystem | fosPathMustExist | fosNoChangeDir
	if hr, _, _ := syscall.SyscallN(method(dlg, vSetOptions), dlg, uintptr(opts)); uint32(hr) != 0 {
		return "", fmt.Errorf("SetOptions 0x%08X", uint32(hr))
	}
	if t, err := syscall.UTF16PtrFromString(title); err == nil {
		syscall.SyscallN(method(dlg, vSetTitle), dlg, uintptr(unsafe.Pointer(t)))
	}
	id := *pickClientGuid // each kind of dialog (by its title) remembers its own last folder
	for _, c := range title {
		id.d1 = id.d1*31 + uint32(c)
	}
	syscall.SyscallN(method(dlg, vSetClientGuid), dlg, uintptr(unsafe.Pointer(&id)))

	owner := ownerWindow()
	if owner != 0 {
		procSetForegroundWnd.Call(owner)
	}
	hr, _, _ = syscall.SyscallN(method(dlg, vShow), dlg, owner)
	if uint32(hr) == hrCancelled {
		return "", errPickCancelled
	}
	if uint32(hr) != 0 {
		return "", fmt.Errorf("Show 0x%08X", uint32(hr))
	}
	var item uintptr
	hr, _, _ = syscall.SyscallN(method(dlg, vGetResult), dlg, uintptr(unsafe.Pointer(&item)))
	if uint32(hr) != 0 || item == 0 {
		return "", fmt.Errorf("GetResult 0x%08X", uint32(hr))
	}
	defer syscall.SyscallN(method(item, vRelease), item)
	var psz uintptr
	hr, _, _ = syscall.SyscallN(method(item, vGetDisplayName), item, sigdnFileSysPath, uintptr(unsafe.Pointer(&psz)))
	if uint32(hr) != 0 || psz == 0 {
		return "", errors.New("the chosen item is not a folder on disk")
	}
	defer procCoTaskMemFree.Call(psz)
	return utf16PtrToString(psz), nil
}

func utf16PtrToString(p uintptr) string {
	if p == 0 {
		return ""
	}
	n := 0
	for *(*uint16)(unsafe.Pointer(p + uintptr(n)*2)) != 0 {
		n++
	}
	return syscall.UTF16ToString(unsafe.Slice((*uint16)(unsafe.Pointer(p)), n))
}

// ownerWindow finds the program's window: the foreground window when it is ours (the user has
// just clicked in it), otherwise a visible top-level browser window of the browser process
// this program started, or one whose title starts with the program's name.
var (
	findOwner   uintptr
	enumOwnerCB = syscall.NewCallback(enumOwner)
	findPIDVal  uint32
)

func windowInfo(hwnd uintptr) (class, text string, pid uint32) {
	buf := make([]uint16, 256)
	n, _, _ := procGetClassNameW.Call(hwnd, uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)))
	class = syscall.UTF16ToString(buf[:n])
	n, _, _ = procGetWindowTextW.Call(hwnd, uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)))
	text = syscall.UTF16ToString(buf[:n])
	procGetWindowPID.Call(hwnd, uintptr(unsafe.Pointer(&pid)))
	return
}

func isOurWindow(hwnd uintptr, pid uint32) bool {
	if hwnd == 0 {
		return false
	}
	if v, _, _ := procIsWindowVisible.Call(hwnd); v == 0 {
		return false
	}
	if o, _, _ := procGetWindow.Call(hwnd, gwOwner); o != 0 {
		return false
	}
	class, text, wpid := windowInfo(hwnd)
	if !strings.HasPrefix(class, "Chrome_WidgetWin") {
		return false
	}
	return (pid != 0 && wpid == pid) || strings.HasPrefix(text, appName)
}

func enumOwner(hwnd, _ uintptr) uintptr {
	if isOurWindow(hwnd, findPIDVal) {
		findOwner = hwnd
		return 0
	}
	return 1
}

func ownerWindow() uintptr {
	pid := uint32(browserPID.Load())
	if fg, _, _ := procGetForegroundWnd.Call(); isOurWindow(fg, pid) {
		return fg
	}
	findOwner, findPIDVal = 0, pid
	procEnumWindows.Call(enumOwnerCB, 0)
	return findOwner
}

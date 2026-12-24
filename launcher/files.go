package main

// Folders and saved files. The page asks this program to show the system's folder dialog, to read
// the files of a chosen folder, and to write results. The program writes them itself, because
// browsers check the files that a page saves: Chrome's Safe Browsing sends the name, size and
// SHA-256 of a saved .nii.gz, .zip or .ranometer file to Google, and names can hold study IDs.
// Files written here pass through no such check, and nothing leaves the computer.
//
// Every folder is reached only by the random token its choice returned to the page. A folder chosen
// to read from cannot be written to. Paths cannot leave the folder (os.Root, which also refuses
// links that lead out of it). Keep this file identical in RANOmeter and the Segmentation Workbench.

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	filesPath    = "/__bts/files" // GET: what is available. Below it: save, folder, holds, f/<token>/<path>
	maxListFiles = 1000000
	maxWrite     = int64(8) << 30
	partSuffix   = ".part"
)

type folderChoice struct {
	dir   string
	root  *os.Root
	write bool
}

var folders struct {
	sync.Mutex
	busy  bool
	last  map[string]string // where the next dialog with the same title starts (memory only)
	open  map[string]*folderChoice
	order []string
}

func newToken() (string, error) {
	b := make([]byte, 16)
	if _, err := rand.Read(b); err != nil {
		return "", err
	}
	return hex.EncodeToString(b), nil
}

func fileError(err error) string {
	switch {
	case errors.Is(err, fs.ErrPermission):
		return "access is denied, or the file is open in another program"
	case errors.Is(err, fs.ErrNotExist):
		return "not found"
	}
	var pe *fs.PathError
	if errors.As(err, &pe) {
		return pe.Err.Error()
	}
	var le *os.LinkError
	if errors.As(err, &le) {
		return le.Err.Error()
	}
	return err.Error()
}

// serveFiles handles everything under filesPath.
func serveFiles(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	p := strings.TrimPrefix(strings.TrimPrefix(r.URL.Path, filesPath), "/")
	if !sameOrigin(r, r.Method != http.MethodGet && r.Method != http.MethodHead) {
		http.Error(w, "forbidden", http.StatusForbidden)
		return
	}
	switch {
	case p == "" && r.Method == http.MethodGet:
		dir, err := downloadsDir()
		writeJSON(w, 200, map[string]any{"dialog": pickerAvailable(), "save": err == nil, "downloads": folderName(dir)})
	case p == "save" && r.Method == http.MethodPost:
		saveDownload(w, r)
	case p == "folder" && r.Method == http.MethodPost:
		chooseFolder(w, r)
	case p == "holds" && r.Method == http.MethodGet:
		folderHolds(w, r)
	case strings.HasPrefix(p, "f/"):
		serveFolderFile(w, r, p[2:])
	default:
		http.Error(w, "not found", http.StatusNotFound)
	}
}

// chooseFolder: POST folder?mode=read|write&title=... shows the folder dialog.
func chooseFolder(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	title, write := q.Get("title"), q.Get("mode") == "write"
	if title == "" || len(title) > 120 {
		title = "Choose a folder"
	}
	folders.Lock()
	if folders.busy {
		folders.Unlock()
		writeJSON(w, 409, map[string]any{"busy": true})
		return
	}
	folders.busy = true
	start := folders.last[title]
	folders.Unlock()
	defer func() { folders.Lock(); folders.busy = false; folders.Unlock() }()
	if st, err := os.Stat(start); start != "" && (err != nil || !st.IsDir()) {
		start = ""
	}
	dir, err := pickFolderNative(title, start)
	switch {
	case errors.Is(err, errPickCancelled):
		writeJSON(w, 200, map[string]any{"cancelled": true})
		return
	case errors.Is(err, errPickUnavailable):
		writeJSON(w, 200, map[string]any{"unavailable": true})
		return
	case err != nil:
		writeJSON(w, 200, map[string]any{"error": "The folder dialog failed (" + err.Error() + ")."})
		return
	}
	token, err := openFolder(filepath.Clean(dir), write)
	if err != nil {
		writeJSON(w, 200, map[string]any{"error": "That folder could not be opened (" + fileError(err) + ")."})
		return
	}
	folders.Lock()
	if folders.last == nil {
		folders.last = map[string]string{}
	}
	folders.last[title] = dir
	folders.Unlock()
	writeJSON(w, 200, map[string]any{"token": token, "name": folderName(dir)})
}

// openFolder registers a folder under a new token. The latest 32 choices stay open.
func openFolder(dir string, write bool) (string, error) {
	root, err := os.OpenRoot(dir)
	if err != nil {
		return "", err
	}
	if write {
		// a folder that cannot be written to is refused now, not after hours of processing
		n := ".check-" + strconv.FormatInt(time.Now().UnixNano(), 36) + partSuffix
		f, err := root.Create(n)
		if err != nil {
			root.Close()
			return "", err
		}
		f.Close()
		_ = root.Remove(n)
	}
	token, err := newToken()
	if err != nil {
		root.Close()
		return "", err
	}
	folders.Lock()
	defer folders.Unlock()
	if folders.open == nil {
		folders.open = map[string]*folderChoice{}
	}
	folders.open[token] = &folderChoice{dir: dir, root: root, write: write}
	folders.order = append(folders.order, token)
	if len(folders.order) > 32 {
		old := folders.order[0]
		folders.order = folders.order[1:]
		folders.open[old].root.Close()
		delete(folders.open, old)
	}
	return token, nil
}

func folderByToken(t string) *folderChoice {
	folders.Lock()
	defer folders.Unlock()
	return folders.open[t] // 128 random bits: no guessing, so a plain lookup is enough
}

// folderHolds: GET holds?out=<token>&in=<token>&root=<name>&sample=<path>&size=<bytes> says whether the
// folder "out" is, or contains, the folder that is read from. A dropped folder has no token: then
// one of its files is looked for in "out" and in its subfolder of that name.
func folderHolds(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	out := folderByToken(q.Get("out"))
	if out == nil {
		http.Error(w, "not found", http.StatusNotFound)
		return
	}
	holds := false
	if in := folderByToken(q.Get("in")); in != nil {
		if a, err := os.Stat(out.dir); err == nil {
			d := in.dir
			if e, err := filepath.EvalSymlinks(d); err == nil {
				d = e
			}
			for i := 0; i < 256; i++ {
				if b, err := os.Stat(d); err == nil && os.SameFile(a, b) {
					holds = true
					break
				}
				up := filepath.Dir(d)
				if up == d {
					break
				}
				d = up
			}
		}
	} else if s := q.Get("sample"); s != "" {
		size, _ := strconv.ParseInt(q.Get("size"), 10, 64)
		for _, p := range []string{s, path.Join(q.Get("root"), s)} {
			if n, ok := cleanRel(p); ok {
				if st, err := out.root.Stat(filepath.FromSlash(n)); err == nil && st.Mode().IsRegular() && st.Size() == size {
					holds = true
				}
			}
		}
	}
	writeJSON(w, 200, map[string]any{"holds": holds})
}

// cleanRel accepts a relative path of plain names and refuses everything else.
func cleanRel(p string) (string, bool) {
	if p == "" || len(p) > 4000 {
		return "", false
	}
	parts := strings.Split(p, "/")
	for _, s := range parts {
		if s == "" || s == "." || s == ".." || strings.ContainsAny(s, "\\\x00") {
			return "", false
		}
	}
	return p, filepath.IsLocal(filepath.FromSlash(p))
}

// writableName: names this program creates must also be valid on Windows.
func writableName(p string) bool {
	for _, s := range strings.Split(p, "/") {
		if len(s) > 200 || strings.ContainsAny(s, `<>:"|?*`) || strings.HasSuffix(s, ".") || strings.HasSuffix(s, " ") {
			return false
		}
		for _, c := range s {
			if c < 32 {
				return false
			}
		}
	}
	return true
}

type listedFile struct {
	Path string `json:"p"`
	Size int64  `json:"n"`
}

// serveFolderFile: f/<token>/?list=all|top lists files; f/<token>/<path> reads (GET, with ranges),
// writes (PUT) or removes (DELETE) one file.
func serveFolderFile(w http.ResponseWriter, r *http.Request, rest string) {
	token, rel, _ := strings.Cut(rest, "/")
	c := folderByToken(token)
	if c == nil {
		http.Error(w, "not found", http.StatusNotFound)
		return
	}
	if rel == "" {
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		list, skipped, tooMany := listAll(c.dir, r.URL.Query().Get("list") != "top")
		writeJSON(w, 200, map[string]any{"files": list, "skipped": skipped, "tooMany": tooMany})
		return
	}
	rel, ok := cleanRel(rel)
	if !ok {
		http.Error(w, "bad path", http.StatusBadRequest)
		return
	}
	name := filepath.FromSlash(rel)
	switch r.Method {
	case http.MethodGet, http.MethodHead:
		f, err := c.root.Open(name)
		if err != nil {
			http.Error(w, "not found", http.StatusNotFound)
			return
		}
		defer f.Close()
		st, err := f.Stat()
		if err != nil || !st.Mode().IsRegular() {
			http.Error(w, "not found", http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "application/octet-stream")
		http.ServeContent(w, r, "", time.Time{}, f)
	case http.MethodPut:
		if !c.write || !writableName(rel) {
			http.Error(w, "forbidden", http.StatusForbidden)
			return
		}
		if err := writeInRoot(c, name, http.MaxBytesReader(w, r.Body, maxWrite)); err != nil {
			writeJSON(w, 500, map[string]any{"error": fileError(err)})
			return
		}
		writeJSON(w, 200, map[string]any{"ok": true})
	case http.MethodDelete:
		if !c.write {
			http.Error(w, "forbidden", http.StatusForbidden)
			return
		}
		if st, err := c.root.Lstat(name); err == nil && st.Mode().IsRegular() {
			if err := c.root.Remove(name); err != nil {
				writeJSON(w, 500, map[string]any{"error": fileError(err)})
				return
			}
		}
		writeJSON(w, 200, map[string]any{"ok": true})
	default:
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
	}
}

// writeInRoot writes to a temporary file beside the target and then puts it in place, so that an
// interrupted write never leaves half a file under the final name.
func writeInRoot(c *folderChoice, name string, body io.Reader) error {
	if dir := filepath.Dir(name); dir != "." {
		made := ""
		for _, d := range strings.Split(dir, string(filepath.Separator)) {
			made = filepath.Join(made, d)
			if err := c.root.Mkdir(made, 0o777); err != nil && !errors.Is(err, fs.ErrExist) {
				return err
			}
		}
	}
	tmp := name + "." + strconv.FormatInt(time.Now().UnixNano(), 36) + partSuffix
	f, err := c.root.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o666)
	if err != nil {
		return err
	}
	_, err = io.Copy(f, body)
	if e := f.Close(); err == nil {
		err = e
	}
	if err == nil {
		// the folder was reached through the root above, so it does not lead outside
		err = os.Rename(filepath.Join(c.dir, tmp), filepath.Join(c.dir, name))
	}
	if err != nil {
		_ = c.root.Remove(tmp)
	}
	return err
}

// listAll lists the regular files of dir (and of its subfolders); links to folders are not followed.
func listAll(dir string, deep bool) (list []listedFile, skipped int, tooMany bool) {
	list = []listedFile{}
	stop := errors.New("stop")
	_ = filepath.WalkDir(dir, func(p string, d fs.DirEntry, e error) error {
		if e != nil {
			skipped++
			if d != nil && d.IsDir() && p != dir {
				return fs.SkipDir
			}
			return nil
		}
		if d.IsDir() {
			if p != dir && (!deep || strings.HasPrefix(d.Name(), ".") || d.Name() == "__MACOSX") {
				return fs.SkipDir
			}
			return nil
		}
		if !d.Type().IsRegular() || strings.HasSuffix(d.Name(), partSuffix) {
			return nil
		}
		info, e := d.Info()
		rel, e2 := filepath.Rel(dir, p)
		if e != nil || e2 != nil {
			skipped++
			return nil
		}
		if len(list) >= maxListFiles {
			tooMany = true
			return stop
		}
		list = append(list, listedFile{Path: filepath.ToSlash(rel), Size: info.Size()})
		return nil
	})
	return list, skipped, tooMany
}

// saveDownload: POST save?name=... writes the body to the Downloads folder under that name, or with a
// number added when it is taken, as a browser does.
func saveDownload(w http.ResponseWriter, r *http.Request) {
	name := r.URL.Query().Get("name")
	if n, ok := cleanRel(name); !ok || strings.Contains(n, "/") || !writableName(n) || strings.HasPrefix(n, ".") {
		http.Error(w, "bad name", http.StatusBadRequest)
		return
	}
	dir, err := downloadsDir()
	if err != nil {
		writeJSON(w, 500, map[string]any{"error": "no Downloads folder"})
		return
	}
	stem, ext := name, ""
	if i := strings.IndexByte(name[1:], '.'); i >= 0 {
		// .nii.gz and other double endings stay together; other dots belong to the name
		ext = filepath.Ext(name)
		if l := strings.ToLower(name); strings.HasSuffix(l, ".nii.gz") {
			ext = name[len(name)-7:]
		}
		stem = strings.TrimSuffix(name, ext)
	}
	tmp, err := os.CreateTemp(dir, ".save-*"+partSuffix)
	if err != nil {
		writeJSON(w, 500, map[string]any{"error": fileError(err)})
		return
	}
	defer os.Remove(tmp.Name())
	_, err = io.Copy(tmp, http.MaxBytesReader(w, r.Body, maxWrite))
	if e := tmp.Close(); err == nil {
		err = e
	}
	if err != nil {
		writeJSON(w, 500, map[string]any{"error": fileError(err)})
		return
	}
	if runtime.GOOS != "windows" {
		_ = os.Chmod(tmp.Name(), 0o644)
	}
	for i := 0; i < 1000; i++ {
		n := name
		if i > 0 {
			n = stem + " (" + strconv.Itoa(i) + ")" + ext
		}
		full := filepath.Join(dir, n)
		// reserve the name first, so that an existing file is never replaced
		f, err := os.OpenFile(full, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
		if errors.Is(err, fs.ErrExist) {
			continue
		}
		if err == nil {
			f.Close()
			if err = os.Rename(tmp.Name(), full); err != nil {
				_ = os.Remove(full)
			}
		}
		if err != nil {
			writeJSON(w, 500, map[string]any{"error": fileError(err)})
			return
		}
		writeJSON(w, 200, map[string]any{"name": n})
		return
	}
	writeJSON(w, 500, map[string]any{"error": "too many files with that name"})
}

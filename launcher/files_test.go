package main

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

type env struct {
	t   *testing.T
	srv *httptest.Server
}

func (e env) do(method, p string, body []byte, origin bool) (int, string) {
	req, _ := http.NewRequest(method, e.srv.URL+p, bytes.NewReader(body))
	if origin {
		req.Header.Set("Origin", e.srv.URL)
	}
	res, err := http.DefaultTransport.RoundTrip(req)
	if err != nil {
		e.t.Fatal(err)
	}
	defer res.Body.Close()
	b, _ := io.ReadAll(res.Body)
	return res.StatusCode, string(b)
}

func newEnv(t *testing.T) env {
	s := httptest.NewServer(http.HandlerFunc(serveFiles))
	t.Cleanup(s.Close)
	return env{t, s}
}

func must(t *testing.T, ok bool, what string) {
	t.Helper()
	if !ok {
		t.Error(what)
	}
}

func TestFolderFiles(t *testing.T) {
	e := newEnv(t)
	base := t.TempDir()
	in, out := filepath.Join(base, "studies"), filepath.Join(base, "results")
	os.MkdirAll(filepath.Join(in, "p 1", ".hidden"), 0o755)
	os.Mkdir(out, 0o755)
	os.WriteFile(filepath.Join(in, "p 1", "t1#a%.nii"), []byte("0123456789"), 0o644)
	os.WriteFile(filepath.Join(in, "p 1", ".hidden", "x"), []byte("x"), 0o644)
	os.WriteFile(filepath.Join(base, "secret.txt"), []byte("secret"), 0o644)
	tin, err := openFolder(in, false)
	if err != nil {
		t.Fatal(err)
	}
	tout, err := openFolder(out, true)
	if err != nil {
		t.Fatal(err)
	}
	f := func(tok, p string) string { return filesPath + "/f/" + tok + "/" + p }
	esc := (&url.URL{Path: "p 1/t1#a%.nii"}).EscapedPath()

	code, b := e.do("GET", f(tin, "")+"?list=all", nil, false)
	must(t, code == 200 && strings.Contains(b, `"p":"p 1/t1#a%.nii","n":10`) && !strings.Contains(b, "hidden"), "list: "+b)
	code, b = e.do("GET", f(tin, esc), nil, false)
	must(t, code == 200 && b == "0123456789", "read: "+b)
	req, _ := http.NewRequest("GET", e.srv.URL+f(tin, esc), nil)
	req.Header.Set("Range", "bytes=2-4")
	res, _ := http.DefaultClient.Do(req)
	rb, _ := io.ReadAll(res.Body)
	must(t, res.StatusCode == 206 && string(rb) == "234", "range read: "+string(rb))

	code, _ = e.do("PUT", f(tin, "new.txt"), []byte("x"), true)
	must(t, code == 403, "a folder chosen for reading is not written to")
	code, _ = e.do("DELETE", f(tin, esc), nil, true)
	must(t, code == 403, "nor deleted from")
	code, _ = e.do("PUT", f(tout, "case_001/seg.nii.gz"), []byte("one"), false)
	must(t, code == 403, "writing needs the page's own origin")
	code, b = e.do("PUT", f(tout, "case_001/seg.nii.gz"), []byte("one"), true)
	must(t, code == 200, "write: "+b)
	code, _ = e.do("PUT", f(tout, "case_001/seg.nii.gz"), []byte("two"), true)
	got, _ := os.ReadFile(filepath.Join(out, "case_001", "seg.nii.gz"))
	must(t, code == 200 && string(got) == "two", "replace: "+string(got))
	ents, _ := os.ReadDir(filepath.Join(out, "case_001"))
	must(t, len(ents) == 1, "no temporary files left")

	for _, p := range []string{"../secret.txt", "..%2Fsecret.txt", "a/../../secret.txt", "%2Fetc%2Fpasswd", "case_001/..%5C..%5Csecret.txt", "./x", "a//b"} {
		for _, m := range []string{"GET", "PUT", "DELETE"} {
			code, b = e.do(m, f(tout, p), []byte("bad"), true)
			must(t, code != 200 && !strings.Contains(b, "secret"), m+" "+p+" refused")
		}
	}
	for _, p := range []string{"a:b", "con%3F.txt", "x.", "tab%09x"} {
		code, _ = e.do("PUT", f(tout, p), []byte("bad"), true)
		must(t, code == 403, "name not valid on Windows refused: "+p)
	}
	sec, _ := os.ReadFile(filepath.Join(base, "secret.txt"))
	must(t, string(sec) == "secret", "the file outside is untouched")
	if runtime.GOOS != "windows" {
		os.Symlink(base, filepath.Join(out, "link"))
		code, b = e.do("GET", f(tout, "link/secret.txt"), nil, true)
		must(t, code == 404 && !strings.Contains(b, "secret"), "a link out of the folder is not followed (read)")
		code, _ = e.do("PUT", f(tout, "link/secret.txt"), []byte("bad"), true)
		sec, _ = os.ReadFile(filepath.Join(base, "secret.txt"))
		must(t, code != 200 && string(sec) == "secret", "a link out of the folder is not followed (write)")
	}
	code, _ = e.do("GET", f(strings.Repeat("0", 32), "x"), nil, false)
	must(t, code == 404, "unknown token refused")
	code, _ = e.do("DELETE", f(tout, "case_001/seg.nii.gz"), nil, true)
	_, err = os.Stat(filepath.Join(out, "case_001", "seg.nii.gz"))
	must(t, code == 200 && os.IsNotExist(err), "remove")

	holds := func(q ...string) bool {
		v := url.Values{}
		for i := 0; i < len(q); i += 2 {
			v.Set(q[i], q[i+1])
		}
		_, b := e.do("GET", filesPath+"/holds?"+v.Encode(), nil, false)
		var j struct{ Holds bool }
		json.Unmarshal([]byte(b), &j)
		return j.Holds
	}
	tbase, _ := openFolder(base, true)
	tsub, _ := openFolder(filepath.Join(in, "p 1"), true)
	tsame, _ := openFolder(in, true)
	must(t, !holds("out", tout, "in", tin), "beside the studies: fine")
	must(t, holds("out", tbase, "in", tin), "the folder above the studies is recognised")
	must(t, holds("out", tsame, "in", tin), "the folder of studies itself is recognised")
	must(t, !holds("out", tsub, "in", tin), "a folder inside the studies: fine")
	must(t, holds("out", tsame, "root", "studies", "sample", "p 1/t1#a%.nii", "size", "10"), "dropped folder: same folder")
	must(t, holds("out", tbase, "root", "studies", "sample", "p 1/t1#a%.nii", "size", "10"), "dropped folder: folder above")
	must(t, !holds("out", tout, "root", "studies", "sample", "p 1/t1#a%.nii", "size", "10"), "dropped folder: elsewhere")
	if runtime.GOOS != "windows" && os.Getuid() != 0 {
		ro := filepath.Join(base, "ro")
		os.Mkdir(ro, 0o555)
		_, err := openFolder(ro, true)
		must(t, err != nil, "a folder that cannot be written to is refused at once")
	}
}

func TestSaveDownload(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses HOME")
	}
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(home, ".config"))
	e := newEnv(t)
	_, b := e.do("GET", filesPath, nil, false)
	must(t, strings.Contains(b, `"save":false`), "no Downloads folder: says so: "+b)
	dl := filepath.Join(home, "Downloads")
	os.Mkdir(dl, 0o755)
	_, b = e.do("GET", filesPath, nil, false)
	must(t, strings.Contains(b, `"save":true`), "Downloads found")
	save := func(n string, origin bool) (int, string) {
		return e.do("POST", filesPath+"/save?name="+url.QueryEscape(n), []byte("data"), origin)
	}
	code, _ := save("a.csv", false)
	must(t, code == 403, "saving needs the page's own origin")
	for _, x := range [][2]string{{"P.1 x_seg.nii.gz", "P.1 x_seg.nii.gz"}, {"P.1 x_seg.nii.gz", "P.1 x_seg (1).nii.gz"}, {"P.1 x_seg.nii.gz", "P.1 x_seg (2).nii.gz"}, {"t.csv", "t.csv"}, {"t.csv", "t (1).csv"}, {"noext", "noext"}, {"noext", "noext (1)"}} {
		code, b := save(x[0], true)
		got, _ := os.ReadFile(filepath.Join(dl, x[1]))
		must(t, code == 200 && strings.Contains(b, `"`+x[1]+`"`) && string(got) == "data", x[0]+" -> "+x[1]+": "+b)
	}
	for _, n := range []string{"../x", "a/b", "", ".hidden", "a\\b", "x?.csv"} {
		code, _ := save(n, true)
		must(t, code == 400, "refused: "+n)
	}
	ents, _ := os.ReadDir(dl)
	must(t, len(ents) == 7, "nothing else in Downloads")
}

func TestAwake(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(serveAwake))
	defer s.Close()
	e := env{t, s}
	code, _ := e.do("POST", awakePath, nil, false)
	must(t, code == 403, "needs the page's own origin")
	code, _ = e.do("POST", awakePath, nil, true)
	must(t, code == 200 && awakeWanted(), "asked: stays awake")
	code, _ = e.do("DELETE", awakePath, nil, true)
	must(t, code == 200 && !awakeWanted(), "ended")
}

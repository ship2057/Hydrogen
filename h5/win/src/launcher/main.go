//go:build windows

// H5Win.exe - minimal Windows launcher for the Hydrogen H5 narrow-task delivery.
// Built with Go 1.20.14 (the last Go release supporting Windows 7 SP1).
// It locates the bundled JRE 8 and starts app\h5win.jar with UTF-8 console settings.
package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
)

func setConsoleUTF8() {
	k32 := syscall.NewLazyDLL("kernel32.dll")
	k32.NewProc("SetConsoleOutputCP").Call(65001)
	k32.NewProc("SetConsoleCP").Call(65001)
}

func firstExisting(paths []string) string {
	for _, p := range paths {
		if p == "" {
			continue
		}
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p
		}
	}
	return ""
}

func main() {
	exe, err := os.Executable()
	if err != nil {
		fmt.Fprintln(os.Stderr, "H5Win: cannot locate own executable:", err)
		os.Exit(1)
	}
	dir := filepath.Dir(exe)
	// Keep relative paths (if any) anchored at the package directory.
	_ = os.Chdir(dir)
	setConsoleUTF8()

	javaCandidates := []string{
		filepath.Join(dir, "runtime", "jre", "bin", "java.exe"),
		filepath.Join(dir, "jre", "bin", "java.exe"),
	}
	if v := os.Getenv("H5WIN_JAVA"); v != "" {
		javaCandidates = append(javaCandidates, v)
	}
	if v := os.Getenv("JAVA_HOME"); v != "" {
		javaCandidates = append(javaCandidates, filepath.Join(v, "bin", "java.exe"))
	}
	if p, err := exec.LookPath("java.exe"); err == nil {
		javaCandidates = append(javaCandidates, p)
	}
	java := firstExisting(javaCandidates)
	if java == "" {
		fmt.Fprintln(os.Stderr, "H5Win: bundled Java 8 runtime not found at runtime\\jre\\bin\\java.exe")
		os.Exit(1)
	}

	jar := filepath.Join(dir, "app", "h5win.jar")
	if _, err := os.Stat(jar); err != nil {
		fmt.Fprintln(os.Stderr, "H5Win: app\\h5win.jar not found:", jar)
		os.Exit(1)
	}
	args := []string{
		"-Dfile.encoding=UTF-8",
		"-Dsun.stdout.encoding=UTF-8",
		"-Dsun.stderr.encoding=UTF-8",
		"-Dh5win.home=" + dir,
		"-jar", jar,
	}
	args = append(args, os.Args[1:]...)
	cmd := exec.Command(java, args...)
	cmd.Dir = dir
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	cmd.Env = append(os.Environ(), "H5WIN_HOME="+dir)
	if err := cmd.Run(); err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			os.Exit(ee.ExitCode())
		}
		fmt.Fprintln(os.Stderr, "H5Win: failed to start Java runtime:", err)
		os.Exit(1)
	}
}

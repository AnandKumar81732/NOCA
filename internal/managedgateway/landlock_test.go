// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package managedgateway

import (
	"context"
	"errors"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/NVIDIA/NOCA/internal/config"
)

const landlockProbeOutput = "noca-kernel: 6.8.0-117-generic\nnoca-lsm: lockdown,capability,landlock,yama,apparmor\n"

const dockerDesktopProbeOutput = "noca-kernel: 6.10.14-linuxkit\nnoca-lsm: capability,bpf\n"

func TestDockerLandlockCheck(t *testing.T) {
	for _, tc := range []struct {
		name   string
		output string
		want   []string
	}{
		{name: "landlock on modern kernel", output: landlockProbeOutput},
		{name: "backported enterprise kernel lists landlock", output: "noca-kernel: 5.14.0-648.el9.x86_64\nnoca-lsm: lockdown,capability,yama,selinux,bpf,landlock\n"},
		{name: "unreadable lsm on modern kernel", output: "noca-kernel: 6.8.0-117-generic\n"},
		{name: "no probe output", output: ""},
		{name: "unparsable kernel", output: "noca-kernel: custom\n"},
		{name: "landlock missing", output: dockerDesktopProbeOutput, want: []string{
			"unix:///tmp/selected.sock", "Landlock is not enabled", "kernel 6.10.14-linuxkit", "active LSMs: capability,bpf",
			"Landlock ABI v3", "Colima", "DOCKER_HOST", "no gateway files were changed",
		}},
		{name: "old kernel with unreadable lsm", output: "noca-kernel: 5.10.0-28-amd64\n", want: []string{
			"predates Landlock", "kernel 5.10.0-28-amd64", "active LSMs: unreadable", "Colima",
		}},
		{name: "old kernel without landlock", output: "noca-kernel: 4.18.0-553.el8_10.x86_64\nnoca-lsm: capability,yama,selinux\n", want: []string{
			"Landlock is not enabled", "kernel 4.18.0-553.el8_10.x86_64",
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assertLandlockCheck(t, checkDockerLandlock("unix:///tmp/selected.sock", tc.output), tc.want)
		})
	}
}

func assertLandlockCheck(t *testing.T, err error, want []string) {
	t.Helper()
	if len(want) == 0 {
		if err != nil {
			t.Fatalf("checkDockerLandlock() = %v, want nil", err)
		}
		return
	}
	if err == nil {
		t.Fatal("checkDockerLandlock() = nil, want Landlock error")
	}
	for _, fragment := range want {
		if !strings.Contains(err.Error(), fragment) {
			t.Fatalf("error %q does not contain %q", err, fragment)
		}
	}
}

func TestDockerProbeReadsSecurityfsThroughReadOnlyMount(t *testing.T) {
	for _, callback := range []bool{true, false} {
		joined := strings.Join(dockerProbeArgs(callback), " ")
		for _, want := range []string{
			"--read-only", "--cap-drop ALL", "--security-opt no-new-privileges", "--user 65534:65534",
			"--mount type=bind,src=/sys/kernel/security,dst=/run/noca-security,readonly", dockerProbeImage,
		} {
			if !strings.Contains(joined, want) {
				t.Fatalf("callback=%v probe missing %q in %s", callback, want, joined)
			}
		}
	}
}

func TestProbeDockerEngineRejectsEngineWithoutLandlock(t *testing.T) {
	for _, tc := range []struct {
		name   string
		goos   string
		output string
		err    error
	}{
		{name: "macOS lookup succeeds", goos: "darwin", output: dockerDesktopProbeOutput + "Name: host.docker.internal\nAddress: 192.168.65.254\n"},
		{name: "macOS lookup fails", goos: "darwin", output: dockerDesktopProbeOutput, err: errors.New("exit status 1")},
		{name: "Linux", goos: "linux", output: dockerDesktopProbeOutput},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := Manager{GOOS: tc.goos, RunCommand: func(context.Context, string, []string, []string) ([]byte, error) {
				return []byte(tc.output), tc.err
			}}
			got, err := m.probeDockerEngine(t.Context(), "unix:///tmp/selected.sock")
			if err == nil || got != "" || !strings.Contains(err.Error(), "Landlock is not enabled") {
				t.Fatalf("probeDockerEngine() = %q, %v; want Landlock error", got, err)
			}
		})
	}
}

func TestProbeDockerEngineFailureDoesNotBlockNativeLinux(t *testing.T) {
	m := Manager{GOOS: "linux", RunCommand: func(context.Context, string, []string, []string) ([]byte, error) {
		return []byte("docker: Error response from daemon: invalid mount config"), errors.New("exit status 125")
	}}
	if got, err := m.probeDockerEngine(t.Context(), "unix:///tmp/selected.sock"); err != nil || got != "127.0.0.1" {
		t.Fatalf("probeDockerEngine() = %q, %v; want loopback callback", got, err)
	}
	m.GOOS = "darwin"
	if _, err := m.probeDockerEngine(t.Context(), "unix:///tmp/selected.sock"); err == nil || !strings.Contains(err.Error(), "resolve native host from Docker network") {
		t.Fatalf("macOS probe failure = %v, want callback lookup error", err)
	}
}

type countingManagedRuntime struct {
	fakeManagedRuntime
	ensured *int
}

func (r countingManagedRuntime) EnsureBinary(ctx context.Context) (string, error) {
	*r.ensured++
	return r.fakeManagedRuntime.EnsureBinary(ctx)
}

func TestNewOwnedRejectsEngineWithoutLandlockBeforeProvisioning(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("DOCKER_HOST", "unix:///tmp/noca-test-docker.sock")
	ensured := 0
	var commands []string
	inspector := &fakeStateInspector{alive: map[int]bool{}}
	manager := Manager{
		GOOS: "darwin", UID: 501, ServiceController: inspector, ProcessInspector: inspector,
		RunCommand: func(_ context.Context, name string, args, _ []string) ([]byte, error) {
			commands = append(commands, name+" "+args[0])
			if name == "docker" && reflect.DeepEqual(args, []string{"info", "--format", "{{.Architecture}}"}) {
				return []byte("aarch64\n"), nil
			}
			if name == "docker" && args[0] == "run" {
				return []byte(dockerDesktopProbeOutput + "Name: host.docker.internal\nAddress: 192.168.65.254\n"), nil
			}
			t.Fatalf("unexpected command %s %v", name, args)
			return nil, nil
		},
	}
	_, err := manager.NewOwned(t.Context(), countingManagedRuntime{ensured: &ensured})
	if err == nil || !strings.Contains(err.Error(), "Landlock is not enabled") {
		t.Fatalf("NewOwned() error = %v, want Landlock error", err)
	}
	if ensured != 0 {
		t.Fatalf("OpenShell binaries were resolved %d time(s) before the Landlock preflight", ensured)
	}
	if !reflect.DeepEqual(commands, []string{"docker info", "docker run"}) {
		t.Fatalf("commands = %v, want only Docker inspection", commands)
	}
	if _, err := os.Stat(config.OpenShellRootDir()); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("OpenShell state was created: %v", err)
	}
}

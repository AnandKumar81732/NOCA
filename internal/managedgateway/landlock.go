// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package managedgateway

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

const (
	dockerProbeSecurityDir    = "/run/noca-security"
	dockerProbeKernelPrefix   = "noca-kernel:"
	dockerProbeLSMPrefix      = "noca-lsm:"
	dockerLandlockProbeScript = `echo "noca-kernel: $(uname -r)"; if lsm=$(cat ` + dockerProbeSecurityDir + `/lsm 2>/dev/null); then echo "noca-lsm: $lsm"; fi`
)

// dockerKernelSecurity is what the engine probe reports about the kernel that
// runs sandbox containers, which is the Docker VM's kernel on macOS.
type dockerKernelSecurity struct {
	kernel   string
	lsms     []string
	lsmKnown bool
}

func parseDockerKernelSecurity(output string) dockerKernelSecurity {
	var security dockerKernelSecurity
	for _, line := range strings.Split(output, "\n") {
		line = strings.TrimSpace(line)
		if value, ok := strings.CutPrefix(line, dockerProbeKernelPrefix); ok {
			security.kernel = strings.TrimSpace(value)
			continue
		}
		if value, ok := strings.CutPrefix(line, dockerProbeLSMPrefix); ok {
			security.lsmKnown = true
			security.lsms = strings.FieldsFunc(value, func(r rune) bool { return r == ',' || r == ' ' })
		}
	}
	return security
}

// checkDockerLandlock fails only on definitive evidence. An unreadable LSM list
// (for example under SELinux) is not proof of absence, and distribution kernels
// such as RHEL 9's 5.14 backport newer Landlock ABIs, so 5.13+ kernels that list
// Landlock are accepted without a version gate.
func checkDockerLandlock(dockerHost, output string) error {
	security := parseDockerKernelSecurity(output)
	if security.lsmKnown && !slices.Contains(security.lsms, "landlock") {
		return landlockUnavailableError(dockerHost, security, "Landlock is not enabled in the engine's kernel")
	}
	if kernelPredatesLandlock(security.kernel) {
		return landlockUnavailableError(dockerHost, security, "the engine's kernel predates Landlock")
	}
	return nil
}

// kernelPredatesLandlock reports whether a kernel release is older than Linux
// 5.13, which introduced Landlock.
func kernelPredatesLandlock(release string) bool {
	major, minor, ok := kernelMajorMinor(release)
	return ok && (major < 5 || major == 5 && minor < 13)
}

func kernelMajorMinor(release string) (int, int, bool) {
	majorText, rest, ok := strings.Cut(release, ".")
	if !ok {
		return 0, 0, false
	}
	end := strings.IndexFunc(rest, func(r rune) bool { return r < '0' || r > '9' })
	if end < 0 {
		end = len(rest)
	}
	major, majorErr := strconv.Atoi(majorText)
	minor, minorErr := strconv.Atoi(rest[:end])
	if majorErr != nil || minorErr != nil {
		return 0, 0, false
	}
	return major, minor, true
}

func landlockUnavailableError(dockerHost string, security dockerKernelSecurity, reason string) error {
	kernel, lsms := security.kernel, "unreadable"
	if kernel == "" {
		kernel = "unknown"
	}
	if security.lsmKnown {
		lsms = strings.Join(security.lsms, ",")
	}
	return fmt.Errorf("docker engine at %s cannot run OpenShell sandboxes: %s (kernel %s; active LSMs: %s). "+
		"OpenShell requires Linux Landlock ABI v3 or newer (Linux 6.2+ with landlock in the active LSM list); Docker Desktop for macOS does not provide it. "+
		"Start a Linux Docker engine with Landlock, such as Colima on macOS, set DOCKER_HOST to its socket "+
		"(for example unix://$HOME/.colima/default/docker.sock), and rerun `noca gateway start`; no gateway files were changed",
		dockerHost, reason, kernel, lsms)
}

package main

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestIsAllowedWebSocketOrigin(t *testing.T) {
	tests := []struct {
		name        string
		origin      string
		host        string
		allowAllDev bool
		want        bool
	}{
		{"empty origin allowed", "", "localhost:8080", false, true},
		{"localhost origin allowed", "http://localhost:5173", "localhost:8080", false, true},
		{"loopback ipv4 allowed", "http://127.0.0.1:5183", "127.0.0.1:8080", false, true},
		{"same host allowed", "https://app.example.com", "app.example.com", false, true},
		{"external origin rejected by default", "https://evil.example.com", "localhost:8080", false, false},
		{"external origin allowed when dev override set", "https://evil.example.com", "localhost:8080", true, true},
		{"malformed origin rejected", "://bad-origin", "localhost:8080", false, false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodGet, "/ws", nil)
			req.Host = tc.host
			if tc.origin != "" {
				req.Header.Set("Origin", tc.origin)
			}
			got := isAllowedWebSocketOrigin(req, tc.allowAllDev)
			if got != tc.want {
				t.Fatalf("isAllowedWebSocketOrigin(%q, %v) = %v, want %v", tc.origin, tc.allowAllDev, got, tc.want)
			}
		})
	}
}

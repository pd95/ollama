package llm

import (
	"context"

	"github.com/ollama/ollama/model/renderers"
)

// SpeechRequest asks a speech model to read Input aloud.
type SpeechRequest struct {
	Input          string          `json:"input"`
	Voice          string          `json:"voice,omitempty"`
	Instructions   string          `json:"instructions,omitempty"`
	Language       string          `json:"language,omitempty"`
	Seed           *uint64         `json:"seed,omitempty"`
	Speed          *float64        `json:"speed,omitempty"`
	ReferenceAudio *ReferenceAudio `json:"reference_audio,omitempty"`
	ReferenceText  string          `json:"reference_text,omitempty"`
	// Prompter maps the request onto llama-server's /tts; runners with their
	// own speech models ignore it.
	Prompter renderers.SpeechPrompter `json:"-"`
}

// ReferenceAudio carries a voice-cloning example. The client resolves file paths.
type ReferenceAudio struct {
	Format string `json:"format"`
	Data   []byte `json:"data"`
}

// MaxSpeechRequestBytes includes base64 audio and the bounded text fields.
const MaxSpeechRequestBytes = 4 << 20

// HasExtendedOptions reports whether a request needs model-specific support.
func (r SpeechRequest) HasExtendedOptions() bool {
	return r.ReferenceAudio != nil || r.ReferenceText != "" || r.Language != "" || r.Seed != nil || r.Instructions != "" || (r.Speed != nil && *r.Speed != 1)
}

// SpeechSampleRate is the rate of the PCM a Speaker streams.
const SpeechSampleRate = 24000

// Speaker is implemented by runners that serve speech models. Speech streams
// SpeechSampleRate mono 16-bit little-endian PCM to fn as it is generated.
type Speaker interface {
	Speech(ctx context.Context, req SpeechRequest, fn func(pcm []byte) error) error
}

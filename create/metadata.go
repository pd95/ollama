package create

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	apertusmetadata "github.com/ollama/ollama/mlxrunner/model/apertus/metadata"
	"github.com/ollama/ollama/mlxrunner/model/deepseek_v41"
	modelparsers "github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/thinking"
	"github.com/ollama/ollama/types/model"
)

// ValidateDecisionOverrides protects the Nemotron scoring route when deriving
// a tag with FROM, where the original architecture metadata is unavailable.
func ValidateDecisionOverrides(sourceRenderer, renderer, parser string) error {
	if sourceRenderer == "nemotron-decision" && (renderer != sourceRenderer || parser != "") {
		return fmt.Errorf("Nemotron decision models require renderer %q and no parser", sourceRenderer)
	}
	return nil
}

// inferSafetensorsConfig derives the manifest config shared by local and
// server-side safetensors imports. Explicit parser and renderer values take
// precedence when compatible with the source model's scoring format.
func inferSafetensorsConfig(modelDir string, cfg sourceModelConfig, parserOverride, rendererOverride string) (model.ConfigV2, error) {
	if cfg.Architecture() == "DeepseekV41ForCausalLM" {
		path := filepath.Join(modelDir, "config.json")
		data, err := os.ReadFile(path)
		if err != nil {
			return model.ConfigV2{}, fmt.Errorf("read %s: %w", path, err)
		}
		if err := deepseek_v41.ValidateConfig(data); err != nil {
			return model.ConfigV2{}, fmt.Errorf("unsupported DeepSeek V4.1 source config: %w", err)
		}
	}
	chatTemplate, err := readChatTemplateStrict(modelDir)
	if err != nil {
		return model.ConfigV2{}, err
	}

	config := model.ConfigV2{ModelFormat: "safetensors"}
	var parserName, rendererName, sourceDecisionRenderer, sourceDecisionName string
	var decisionModel, decisionVision bool
	switch cfg.Architecture() {
	case "Qwen3ASRForConditionalGeneration":
		if cfg.ThinkerConfig.ModelType == "qwen3_forced_aligner" {
			if parserOverride != "" || rendererOverride != "" {
				return model.ConfigV2{}, fmt.Errorf("Qwen3-ForcedAligner uses native alignment, without a chat parser or renderer")
			}
			break
		}
		if parserOverride != "" || (rendererOverride != "" && rendererOverride != "qwen3-asr") {
			return model.ConfigV2{}, fmt.Errorf("Qwen3-ASR requires its qwen3-asr renderer and no chat parser")
		}
		rendererName = "qwen3-asr"
	case qwen3TTSArchitecture, kokoroArchitecture, voxtralTTSArchitecture, chatterboxArchitecture, chatterboxTurboArchitecture:
		// The speech tokenizer's Qwen family name does not imply a chat renderer.
		if parserOverride != "" || rendererOverride != "" {
			return model.ConfigV2{}, fmt.Errorf("%s does not support chat parsers or renderers", cfg.Architecture())
		}
	case "Qwen3_5Model":
		hasSidecar, err := hasPplxSidecar(modelDir)
		if err != nil {
			return model.ConfigV2{}, err
		}
		if !hasSidecar {
			return model.ConfigV2{}, fmt.Errorf("Qwen3_5Model requires decision sidecars")
		}
		format, err := qwenDecisionFormat(modelDir)
		if err != nil {
			return model.ConfigV2{}, err
		}
		rendererName = "pplx"
		if format == d3FormatID {
			rendererName = "d3"
		}
		sourceDecisionRenderer = rendererName
		sourceDecisionName = "Qwen3.5 decision models"
		decisionModel = true
		decisionVision = cfg.VisionConfig != nil
	case "NemotronForDecision":
		rendererName, decisionModel = "nemotron-decision", true
		sourceDecisionRenderer = rendererName
		sourceDecisionName = "Nemotron decision models"
	case "ClefForDecision", "Clef2ForDecision":
		rendererName, decisionModel = "clef", true
		decisionVision = cfg.VisionConfig != nil
		if cfg.Architecture() == "Clef2ForDecision" {
			sourceDecisionRenderer = rendererName
			sourceDecisionName = "Clef 2 imports"
			config.ModelFamily = "clef2"
		}
	case "StrandsDeciderForDecision":
		rendererName, decisionModel = "strands", true
	case "KevForDecision":
		rendererName, decisionModel = "kev", true
	// The staged architecture ID selects AutoTrust's decision runner for the
	// publisher's Qwen3.5 checkpoint.
	case "AutoTrustDecision":
		rendererName, decisionModel = "autotrust-decision", true
		decisionVision = cfg.VisionConfig != nil
	case "LayaForDecision":
		decisionModel = true
	case "D1Model":
		rendererName, decisionModel, decisionVision = "d1", true, true
	default:
		apertusVariant := detectApertus1p1Variant(modelDir, cfg)
		if err := validateApertus1p1Variant(apertusVariant); err != nil {
			return model.ConfigV2{}, err
		}
		switch apertusVariant {
		case apertus1p1Instruct:
			parserName, rendererName = "apertus1p1", "apertus1p1"
		case apertus1p1Base:
		default:
			parserName, err = parserNameForConfig(modelDir, cfg, chatTemplate)
			if err != nil {
				return model.ConfigV2{}, err
			}
			rendererName, err = rendererNameForConfig(modelDir, cfg, chatTemplate)
			if err != nil {
				return model.ConfigV2{}, err
			}
		}
	}
	if parserOverride != "" {
		parserName = parserOverride
	}
	if rendererOverride != "" {
		rendererName = rendererOverride
	}
	if sourceDecisionRenderer != "" && (rendererName != sourceDecisionRenderer || parserName != "") {
		return model.ConfigV2{}, fmt.Errorf("%s require renderer %q and no parser (got renderer %q, parser %q)", sourceDecisionName, sourceDecisionRenderer, rendererName, parserName)
	}

	var capabilities []string
	if cfg.Architecture() == "Qwen3ASRForConditionalGeneration" {
		if cfg.ThinkerConfig.ModelType == "qwen3_forced_aligner" {
			capabilities = []string{"alignment", "audio"}
		} else {
			capabilities = []string{"completion", "audio"}
		}
	} else if decisionModel {
		capabilities = []string{"decision"}
		if decisionVision {
			capabilities = append(capabilities, "vision")
		}
		if cfg.Architecture() == "D1Model" && cfg.ModelType == "lfm3_omni" {
			capabilities = append(capabilities, "audio")
		}
	} else if isPhononArchitecture(cfg.Architecture()) || (cfg.Architecture() == qwen3TTSArchitecture || cfg.Architecture() == kokoroArchitecture || cfg.Architecture() == voxtralTTSArchitecture || cfg.Architecture() == chatterboxArchitecture || cfg.Architecture() == chatterboxTurboArchitecture) {
		capabilities = []string{"speech"}
	} else if sourceConfigHasApertus1p5(cfg) {
		vision, audio := false, false
		if inv, err := ReadInventory(modelDir); err == nil {
			vision, audio = apertus1p5MediaCapabilities(inv)
		}
		capabilities = []string{"completion"}
		if vision {
			capabilities = append(capabilities, "vision")
		}
		if audio {
			capabilities = append(capabilities, "audio")
		}
		capabilities = append(capabilities, "tools", "thinking")
	} else {
		capabilities = inferCompletionCapabilitiesFromConfig(cfg, chatTemplate, parserName)
	}
	if cfg.Architecture() == "DeepseekV41ForCausalLM" {
		capabilities = []string{"completion"}
		if cfg.VisionConfig != nil {
			capabilities = append(capabilities, "vision")
		}
	}
	if rendererName == "lfm3-omni" || rendererName == "lfm3-audio" {
		capabilities = lfm3AudioCapabilities(capabilities)
	}
	modelFamily := inferModelFamilyFromConfig(cfg)
	generationDefaults, err := readHFGenerationDefaults(modelDir)
	if err != nil {
		return model.ConfigV2{}, err
	}

	if modelFamily != "" {
		config.ModelFamily = modelFamily
		config.ModelFamilies = modelFamilies(modelFamily)
	}
	config.Parser = parserName
	config.Renderer = rendererName
	config.Capabilities = capabilities
	config.GenerationDefaults = generationDefaults
	return config, nil
}

func modelFamilies(family string) []string {
	if family == "" {
		return nil
	}
	return []string{family}
}

func inferModelFamilyFromConfig(cfg sourceModelConfig) string {
	if cfg.Architecture() == "Qwen3ASRForConditionalGeneration" {
		if cfg.ThinkerConfig.ModelType == "qwen3_forced_aligner" {
			return "qwen3_forced_aligner"
		}
		return "qwen3_asr"
	}
	for _, id := range sourceConfigIdentifiers(cfg) {
		if isApertusFamily(id) || isApertus1p5Family(id) {
			return "apertus"
		}
		if isGPTOSSFamily(id) {
			return "gptoss"
		}
	}
	return ""
}

func isGPTOSSFamily(s string) bool {
	s = strings.ToLower(s)
	return strings.Contains(s, "gptoss") || strings.Contains(s, "gpt_oss") || strings.Contains(s, "gpt-oss")
}

func isApertusFamily(s string) bool {
	s = strings.ToLower(s)
	return s == "apertus" || s == "apertusforcausallm"
}

func isApertus1p0SourceConfig(cfg sourceModelConfig, parserName string) bool {
	if parserName != "apertus" {
		return false
	}
	for _, id := range sourceConfigIdentifiers(cfg) {
		if isApertusFamily(id) {
			return true
		}
	}
	return false
}

func readHFGenerationDefaults(modelDir string) (model.GenerationDefaults, error) {
	path := filepath.Join(modelDir, "generation_config.json")
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	} else if err != nil {
		return nil, fmt.Errorf("read %s: %w", path, err)
	}

	defaults, err := model.ParseHFGenerationDefaults(data)
	if err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	return defaults, nil
}

func readChatTemplateStrict(modelDir string) (string, error) {
	tokenizerConfig := filepath.Join(modelDir, "tokenizer_config.json")
	if data, err := os.ReadFile(tokenizerConfig); err == nil {
		var cfg struct {
			ChatTemplate string `json:"chat_template"`
		}
		if err := json.Unmarshal(data, &cfg); err != nil {
			return "", fmt.Errorf("parse %s: %w", tokenizerConfig, err)
		}
		if cfg.ChatTemplate != "" {
			return cfg.ChatTemplate, nil
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return "", fmt.Errorf("read %s: %w", tokenizerConfig, err)
	}

	chatTemplatePath := filepath.Join(modelDir, "chat_template.jinja")
	data, err := os.ReadFile(chatTemplatePath)
	if err == nil {
		return string(data), nil
	}
	if errors.Is(err, os.ErrNotExist) {
		return "", nil
	}
	return "", fmt.Errorf("read %s: %w", chatTemplatePath, err)
}

func inferCompletionCapabilitiesFromConfig(cfg sourceModelConfig, chatTemplate, parserName string) []string {
	capabilities := []string{"completion"}

	caps := detectCapabilitiesFromConfig(cfg, chatTemplate)
	if caps.vision {
		capabilities = append(capabilities, "vision")
	}
	if caps.audio {
		capabilities = append(capabilities, "audio")
	}

	var builtinParser modelparsers.Parser
	if parserName != "" {
		builtinParser = modelparsers.ParserForName(parserName)
	}
	if builtinParser != nil && builtinParser.HasToolSupport() {
		capabilities = append(capabilities, "tools")
	}
	if caps.thinking || (builtinParser != nil && builtinParser.HasThinkingSupport() && !isApertus1p0SourceConfig(cfg, parserName)) {
		capabilities = append(capabilities, "thinking")
	}

	return capabilities
}

func sourceConfigHasApertus1p5(cfg sourceModelConfig) bool {
	for _, id := range sourceConfigIdentifiers(cfg) {
		if isApertus1p5Family(id) {
			return true
		}
	}
	return false
}

func apertus1p5MediaCapabilities(inv Inventory) (vision, audio bool) {
	cfg, err := apertusmetadata.ParseConfig(inv.RawConfig)
	if err != nil {
		return false, false
	}
	descriptors := make(map[string]apertusmetadata.TensorDescriptor, len(inv.Tensors))
	for name, tensor := range inv.Tensors {
		descriptors[name] = apertusmetadata.TensorDescriptor{Dtype: tensor.Dtype, Shape: slices.Clone(tensor.Shape)}
	}
	return apertusmetadata.ValidateVisionInventory(cfg, descriptors) == nil,
		apertusmetadata.ValidateAudioInventory(cfg, descriptors) == nil
}

type modelCapabilities struct {
	vision   bool
	audio    bool
	thinking bool
}

func detectCapabilitiesFromConfig(cfg sourceModelConfig, chatTemplate string) modelCapabilities {
	return modelCapabilities{
		vision: cfg.VisionConfig != nil || cfg.HasVision,
		audio:  cfg.AudioConfig != nil || cfg.SoundConfig != nil,
		thinking: thinking.TemplateSupportsThinking(chatTemplate) ||
			alwaysSupportsThinking(cfg.Architectures, cfg.ModelType),
	}
}

func alwaysSupportsThinking(architectures []string, modelType string) bool {
	if isQwen35Family(modelType) || isQwen4Family(modelType) {
		return true
	}
	for _, arch := range architectures {
		if isQwen35Family(arch) || isQwen4Family(arch) {
			return true
		}
	}
	return false
}

func isQwen35Family(s string) bool {
	s = strings.ToLower(s)
	return strings.Contains(s, "qwen3_5") || strings.Contains(s, "qwen3next")
}

func isQwen4Family(s string) bool {
	s = strings.ToLower(s)
	return strings.Contains(s, "qwen4exp") || strings.Contains(s, "qwen4_exp") || isQwen4Moe(s)
}

// isQwen4Moe matches the open-source Qwen4 architecture, which has its own chat
// encoding; qwen4_exp checkpoints keep the qwen3.8 format.
func isQwen4Moe(s string) bool {
	s = strings.ToLower(s)
	return strings.Contains(s, "qwen4moe") || strings.Contains(s, "qwen4_moe")
}

func isApertus1p5Family(s string) bool {
	s = strings.ToLower(s)
	return strings.Contains(s, "apertus1p5") || strings.Contains(s, "apertus-1.5") || strings.Contains(s, "apertus_1_5")
}

type apertus1p1Variant uint8

const (
	apertus1p1NotMini apertus1p1Variant = iota
	apertus1p1Base
	apertus1p1Instruct
	apertus1p1Invalid
)

func validateApertus1p1Variant(variant apertus1p1Variant) error {
	if variant == apertus1p1Invalid {
		return fmt.Errorf("apertus v1.1 Mini metadata is incomplete: tokenizer.json and any chat template must contain <SPECIAL_61> through <SPECIAL_72>")
	}
	return nil
}

func detectApertus1p1Variant(modelDir string, cfg sourceModelConfig) apertus1p1Variant {
	isApertus := false
	for _, id := range sourceConfigIdentifiers(cfg) {
		if isApertusFamily(id) {
			isApertus = true
			break
		}
	}
	ropeType := cfg.RopeScaling.RopeType
	if ropeType == "" {
		ropeType = cfg.RopeScaling.Type
	}
	if ropeType == "" {
		ropeType = "default"
	}
	if !isApertus || cfg.MaxPositionEmbeddings != 4096 || cfg.RopeTheta != 500000 ||
		(!strings.EqualFold(ropeType, "default") && !strings.EqualFold(ropeType, "linear")) {
		return apertus1p1NotMini
	}
	tokenizerData, err := os.ReadFile(filepath.Join(modelDir, "tokenizer.json"))
	if err != nil || !hasApertus1p1SpecialTokenSignature(string(tokenizerData)) {
		return apertus1p1Invalid
	}
	template, present := readApertus1p1ChatTemplate(modelDir)
	if !present {
		return apertus1p1Base
	}
	if !hasApertus1p1SpecialTokenSignature(template) {
		return apertus1p1Invalid
	}
	return apertus1p1Instruct
}

func readApertus1p1ChatTemplate(modelDir string) (string, bool) {
	if data, err := os.ReadFile(filepath.Join(modelDir, "tokenizer_config.json")); err == nil {
		var cfg map[string]json.RawMessage
		if json.Unmarshal(data, &cfg) != nil {
			return "", true
		}
		if raw, ok := cfg["chat_template"]; ok && !bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
			var template string
			if json.Unmarshal(raw, &template) != nil {
				return "", true
			}
			return template, true
		}
	}
	if data, err := os.ReadFile(filepath.Join(modelDir, "chat_template.jinja")); err == nil {
		return string(data), true
	}
	return "", false
}

func hasApertus1p1SpecialTokenSignature(value string) bool {
	for id := 61; id <= 72; id++ {
		if !strings.Contains(value, fmt.Sprintf("<SPECIAL_%d>", id)) {
			return false
		}
	}
	return true
}

func qwen35RendererNameFromTemplate(chatTemplate string) string {
	if strings.Contains(chatTemplate, "resolved_reasoning_effort") &&
		strings.Contains(chatTemplate, "preserve_thinking") {
		return "qwen3.8"
	}
	return "qwen3.5"
}

// Gemma 4 fine-tunes share architecture IDs. Recognize the publisher's
// content-before-tool-calls template from its output expressions, not the
// local model name or the presence of thinking controls shared by other variants.
func gemma4RendererNameFromTemplate(chatTemplate string) string {
	content := strings.Index(chatTemplate, "{{- captured_content -}}")
	toolCall := strings.Index(chatTemplate, "'<|tool_call>call:'")
	if content >= 0 && toolCall > content {
		return "gemma4-nemotron"
	}
	return "gemma4"
}

func lagunaRendererParserNameFromTemplate(modelDir, chatTemplate string) (string, error) {
	const poolsideV1Marker = "laguna_glm_thinking_v8"

	if strings.Contains(chatTemplate, poolsideV1Marker) {
		return "poolside-v1", nil
	}

	chatTemplatePath := filepath.Join(modelDir, "chat_template.jinja")
	data, err := os.ReadFile(chatTemplatePath)
	if err == nil && strings.Contains(string(data), poolsideV1Marker) {
		return "poolside-v1", nil
	}
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return "", fmt.Errorf("read %s: %w", chatTemplatePath, err)
	}
	return "laguna", nil
}

// Nemotron 3.5 replaces inline /think toggles with request-controlled thinking
// and adds a reasoning-effort marker. The architecture names do not distinguish
// these prompt formats, but both use the same thinking/tool-call output syntax
// and therefore the nemotron-3-nano parser.
func nemotronRendererNameFromTemplate(modelDir, chatTemplate string) (string, error) {
	const v35Marker = "{reasoning effort: efficient}"

	chatTemplatePath := filepath.Join(modelDir, "chat_template.jinja")
	data, err := os.ReadFile(chatTemplatePath)
	if err == nil && strings.Contains(string(data), v35Marker) {
		return "nemotron-3.5-nano", nil
	}
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return "", fmt.Errorf("read %s: %w", chatTemplatePath, err)
	}
	if strings.Contains(chatTemplate, v35Marker) {
		return "nemotron-3.5-nano", nil
	}
	return "nemotron-3-nano", nil
}

func sourceConfigIdentifiers(cfg sourceModelConfig) []string {
	ids := append([]string(nil), cfg.Architectures...)
	return append(ids, cfg.ModelType, cfg.LLMConfig.ModelType)
}

func parserNameForConfig(modelDir string, cfg sourceModelConfig, chatTemplate string) (string, error) {
	for _, id := range sourceConfigIdentifiers(cfg) {
		name, err := parserNameForIdentifier(modelDir, id, chatTemplate)
		if err != nil || name != "" {
			return name, err
		}
	}
	return "", nil
}

func parserNameForIdentifier(modelDir, s, chatTemplate string) (string, error) {
	s = strings.ToLower(s)
	switch {
	case s == "glmmoedsaforcausallm", s == "glm_moe_dsa", s == "glm5nextforconditionalgeneration", s == "glm5_next":
		return "glm-5.3", nil
	case s == "deepseekv41forcausallm" || s == "deepseek_v41":
		return "deepseek-v41", nil
	case s == "ricursiveforcausallm" || s == "ricursive":
		return "ripple", nil
	case strings.Contains(s, "flint"):
		return "flint", nil
	case strings.HasPrefix(s, "lfm3"):
		return lfm3RendererParserName(s), nil
	case isApertusFamily(s), isApertus1p5Family(s):
		return "apertus", nil
	case strings.HasPrefix(s, "museglimmer") || s == "muse_glimmer":
		return "glimmer", nil
	case strings.Contains(s, "laguna"):
		return lagunaRendererParserNameFromTemplate(modelDir, chatTemplate)
	case strings.Contains(s, "cohere2moe") || strings.Contains(s, "cohere2_moe"):
		return "cohere", nil
	case isGPTOSSFamily(s):
		return "harmony", nil
	case strings.Contains(s, "glm4") || strings.Contains(s, "glm-4"):
		return "glm-4.7", nil
	case strings.Contains(s, "deepseek"):
		return "deepseek3", nil
	case strings.Contains(s, "gemma4"):
		return "gemma4", nil
	case isQwen4Moe(s):
		return "qwen4", nil
	case isQwen4Family(s), isQwen35Family(s):
		return "qwen3.5", nil
	case strings.Contains(s, "qwen3"):
		return "qwen3", nil
	case strings.Contains(s, "nemotronh") || strings.Contains(s, "nemotron_h"):
		return "nemotron-3-nano", nil
	default:
		return "", nil
	}
}

func rendererNameForConfig(modelDir string, cfg sourceModelConfig, chatTemplate string) (string, error) {
	for _, id := range sourceConfigIdentifiers(cfg) {
		name, err := rendererNameForIdentifier(modelDir, id, chatTemplate)
		if err != nil || name != "" {
			return name, err
		}
	}
	return "", nil
}

func rendererNameForIdentifier(modelDir, s, chatTemplate string) (string, error) {
	s = strings.ToLower(s)
	switch {
	case s == "glmmoedsaforcausallm", s == "glm_moe_dsa":
		return "glm-5.3", nil
	case s == "glm5nextforconditionalgeneration", s == "glm5_next":
		return "glm-5.3-flash", nil
	case s == "deepseekv41forcausallm" || s == "deepseek_v41":
		return "deepseek-v41", nil
	case s == "ricursiveforcausallm" || s == "ricursive":
		return "ripple", nil
	case strings.Contains(s, "flint"):
		return "flint", nil
	case strings.HasPrefix(s, "lfm3"):
		return lfm3RendererParserName(s), nil
	case isApertus1p5Family(s):
		return "apertus1p5", nil
	case isApertusFamily(s):
		return "apertus", nil
	case strings.HasPrefix(s, "museglimmer") || s == "muse_glimmer":
		return "glimmer", nil
	case strings.Contains(s, "laguna"):
		return lagunaRendererParserNameFromTemplate(modelDir, chatTemplate)
	case strings.Contains(s, "cohere2moe") || strings.Contains(s, "cohere2_moe"):
		return "cohere", nil
	case strings.Contains(s, "molmo3"):
		return "molmo3", nil
	case strings.Contains(s, "gemma4"):
		return gemma4RendererNameFromTemplate(chatTemplate), nil
	case strings.Contains(s, "glm4") || strings.Contains(s, "glm-4"):
		return "glm-4.7", nil
	case strings.Contains(s, "deepseek"):
		return "deepseek3", nil
	case isQwen4Moe(s):
		return "qwen4", nil
	case isQwen4Family(s):
		return "qwen3.8", nil
	case isQwen35Family(s):
		return qwen35RendererNameFromTemplate(chatTemplate), nil
	case strings.Contains(s, "qwen3"):
		return "qwen3-coder", nil
	case s == "nemotronh_omni_reasoning_v3":
		return "nemotron-3.5-super", nil
	case strings.Contains(s, "nemotronh") || strings.Contains(s, "nemotron_h"):
		return nemotronRendererNameFromTemplate(modelDir, chatTemplate)
	default:
		return "", nil
	}
}

// lfm3RendererParserName maps an LFM3 identifier to its template branch.
func lfm3RendererParserName(s string) string {
	switch {
	case strings.Contains(s, "omni"):
		return "lfm3-omni"
	case strings.Contains(s, "audio"):
		return "lfm3-audio"
	default:
		return "lfm3"
	}
}

// lfm3AudioCapabilities marks LFM3 Audio and Omni as audio-input models served
// without thinking (their templates mention <think>) that also speak through
// /v1/audio/speech.
func lfm3AudioCapabilities(caps []string) []string {
	out := []string{}
	for _, c := range caps {
		if c != "audio" && c != "thinking" {
			out = append(out, c)
		}
	}
	return append(out, "audio", "speech")
}

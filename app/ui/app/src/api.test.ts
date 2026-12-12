import { afterEach, describe, expect, it, vi } from "vitest";
const { listModels, showModel } = vi.hoisted(() => ({
  listModels: vi.fn(),
  showModel: vi.fn(),
}));
vi.mock("./lib/ollama-client", () => ({
  ollamaClient: { list: listModels, show: showModel },
}));

import {
  fetchConnectUrl,
  getModelCapabilities,
  getModels,
  sendMessage,
  getClaudeDesktopAvailableModels,
  getClaudeDesktopModelsSettings,
  getCodexDesktopModelsSettings,
  getIntegrationStatuses,
  checkForUpdates,
  getSettings,
  installUpdate,
} from "./api";
import { Model } from "@/gotypes";

describe("sendMessage", () => {
  const partial = { eventName: "chat", content: "partial" };
  const downloadDone = { eventName: "download", done: true };
  const done = { eventName: "done" };
  const backendError = {
    eventName: "error",
    error: "Please sign in",
    code: "cloud_unauthorized",
  };
  const interruption = {
    eventName: "error",
    error: "The request was interrupted.",
  };

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  async function collectEvents(body: BodyInit, controller?: AbortController) {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body)));
    const events = [];
    for await (const event of sendMessage(
      "chat-id",
      "hello",
      new Model({ model: "test" }),
      undefined,
      controller?.signal,
    )) {
      events.push(event);
      controller?.abort();
    }
    return events;
  }

  it.each([
    {
      name: "partial text and no terminal event after a completed download",
      sent: [downloadDone, partial],
      expected: [downloadDone, partial, interruption],
    },
    {
      name: "completed download followed by the chat done event",
      sent: [downloadDone, done],
      expected: [downloadDone, done],
    },
    {
      name: "a handler error after partial text",
      sent: [partial, { error: "failed to save message" }],
      expected: [
        partial,
        { eventName: "error", error: "failed to save message" },
      ],
    },
    {
      name: "a coded backend error followed by a bare handler error",
      sent: [backendError, { error: "failed to fetch model" }],
      expected: [backendError],
    },
  ])("handles $name", async ({ sent, expected }) => {
    const body = sent.map((event) => JSON.stringify(event)).join("\n");
    expect(await collectEvents(body)).toMatchObject(expected);
  });

  it("reports an interruption when the connection resets", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    let sent = false;
    const body = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (sent) {
          controller.error(new TypeError("network error"));
          return;
        }
        sent = true;
        controller.enqueue(
          new TextEncoder().encode(JSON.stringify(partial) + "\n"),
        );
      },
    });
    expect(await collectEvents(body)).toMatchObject([partial, interruption]);
  });

  it("ends quietly when a cancelled stream closes", async () => {
    const body = JSON.stringify(partial) + "\n";
    const events = await collectEvents(body, new AbortController());
    expect(events).toMatchObject([partial]);
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("desktop model settings", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("requests summaries and catalogs through the configured API server", async () => {
    const response = { settings: { selected: ["saved-model"] } };
    const fetch = vi
      .fn()
      .mockResolvedValue(new Response(JSON.stringify(response)));
    vi.stubGlobal("fetch", fetch);
    await expect(getCodexDesktopModelsSettings(false)).resolves.toEqual(
      response,
    );
    expect(fetch).toHaveBeenLastCalledWith(
      "http://127.0.0.1:3001/api/v1/integrations/chatgpt/models?catalog=false",
      { signal: undefined },
    );
    fetch.mockResolvedValue(new Response(JSON.stringify({ installed: true })));
    const controller = new AbortController();
    await expect(
      getClaudeDesktopModelsSettings(true, controller.signal),
    ).resolves.toEqual({ installed: true });
    expect(fetch).toHaveBeenLastCalledWith(
      "http://127.0.0.1:3001/api/v1/integrations/claude-desktop/models?catalog=true",
      { signal: controller.signal },
    );
  });

  it("rejects failed discovery responses", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response("timed out", { status: 504 })),
    );
    await expect(getCodexDesktopModelsSettings(true)).rejects.toThrow("504");
  });
});

describe("picker capability discovery", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("preserves model size and runtime details from list and show metadata", async () => {
    const details = {
      format: "gguf",
      runner: "ggml",
      parameter_size: "8B",
      quantization_level: "Q4_K_M",
      context_length: 32768,
    };
    listModels.mockResolvedValue({
      models: [
        { name: "my-alias", digest: "one", size: 4_900_000_000, details },
      ],
    });
    const models = await getModels();
    expect(models[0].size).toBe(4_900_000_000);
    expect(models[0].metadata).toMatchObject({
      format: "gguf",
      runner: "ggml",
      parameterSize: "8B",
      quantization: "Q4_K_M",
      contextLength: 32768,
    });
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            details: { ...details, context_length: undefined },
            model_info: {
              "general.architecture": "llama",
              "llama.context_length": 65536,
            },
          }),
        ),
      ),
    );
    expect((await getModelCapabilities("my-alias")).metadata).toMatchObject({
      format: "gguf",
      runner: "ggml",
      contextLength: 65536,
    });
  });

  it("preserves exact-tag capability metadata from the model list", async () => {
    listModels.mockResolvedValue({
      models: [
        {
          name: "my-alias:latest",
          digest: "one",
          capabilities: ["completion", "vision", "audio"],
          details: {},
        },
        {
          name: "my-alias:text",
          digest: "two",
          capabilities: ["completion"],
          details: {},
        },
        { name: "unknown:latest", digest: "three", details: {} },
      ],
    });
    const models = await getModels();
    expect(models.map((model) => model.capabilities)).toEqual([
      ["completion", "vision", "audio"],
      ["completion"],
      undefined,
    ]);
    expect(models.map((model) => model.model)).toEqual([
      "my-alias",
      "my-alias:text",
      "unknown",
    ]);
  });

  it("rejects failed discovery rather than claiming no capabilities", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(new Response("not downloaded", { status: 404 })),
    );
    vi.spyOn(console, "error").mockImplementation(() => {});
    await expect(getModelCapabilities("unknown")).rejects.toThrow();
    vi.restoreAllMocks();
  });
});

describe("picker model search", () => {
  afterEach(() => {
    listModels.mockReset();
    vi.unstubAllGlobals();
  });

  function installedModels() {
    return [
      { name: "apertus:latest", digest: "plain" },
      {
        name: "pd95/apertus-mlx:latest",
        digest: "namespaced",
        capabilities: ["completion", "vision"],
      },
      { name: "pd95/apertus-mini-mlx:1.5b", digest: "mini" },
      { name: "gemma4:12b", digest: "other" },
    ];
  }

  it("finds terms anywhere in installed names, including namespaces and tags", async () => {
    listModels.mockResolvedValue({ models: installedModels() });
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockImplementation(
          async () =>
            new Response(JSON.stringify({ error: "not in registry" })),
        ),
    );
    const cases: [string, string[]][] = [
      ["apert", ["apertus", "pd95/apertus-mlx", "pd95/apertus-mini-mlx:1.5b"]],
      [
        " APERT ",
        ["apertus", "pd95/apertus-mlx", "pd95/apertus-mini-mlx:1.5b"],
      ],
      ["MINI-MLX", ["pd95/apertus-mini-mlx:1.5b"]],
      ["1.5b", ["pd95/apertus-mini-mlx:1.5b"]],
      ["pd95/", ["pd95/apertus-mlx", "pd95/apertus-mini-mlx:1.5b"]],
    ];
    for (const [query, expected] of cases) {
      expect((await getModels(query)).map((model) => model.model)).toEqual(
        expected,
      );
    }
  });

  it("keeps exact installed matches and their metadata without registry duplicates", async () => {
    listModels.mockResolvedValue({ models: installedModels() });
    const fetch = vi.fn();
    vi.stubGlobal("fetch", fetch);
    const models = await getModels("pd95/apertus-mlx");
    expect(models).toHaveLength(1);
    expect(models[0]).toMatchObject({
      model: "pd95/apertus-mlx",
      digest: "namespaced",
      capabilities: ["completion", "vision"],
    });
    expect(fetch).not.toHaveBeenCalled();
  });

  it("keeps substring matches when adding an available registry model", async () => {
    listModels.mockResolvedValue({ models: installedModels().slice(1) });
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(JSON.stringify({ stale: false }))),
    );
    const models = await getModels("apertus");
    expect(models.map((model) => model.model)).toEqual([
      "pd95/apertus-mlx",
      "pd95/apertus-mini-mlx:1.5b",
      "apertus",
    ]);
    expect(models[0].digest).toBe("namespaced");
    expect(models[0].capabilities).toEqual(["completion", "vision"]);
    expect(models[2].digest).toBeUndefined();
  });
});

describe("fetchConnectUrl", () => {
  it("requests a desktop handoff after account creation", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            signin_url:
              "https://ollama.com/connect?name=MacBook&key=public-key",
          }),
          { status: 401 },
        ),
      ),
    );

    await expect(fetchConnectUrl()).resolves.toBe(
      "https://ollama.com/connect?name=MacBook&key=public-key&launch=true",
    );
  });
});

describe("getIntegrationStatuses", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("returns desktop and launcher integration metadata", async () => {
    const fetch = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify([
          {
            id: "claude-desktop",
            name: "Claude",
            description: "Use Ollama models in Claude Desktop",
            installed: true,
          },
          {
            id: "opencode",
            name: "OpenCode",
            description: "Open-source coding agent",
            command: "ollama launch opencode",
          },
        ]),
        { status: 200 },
      ),
    );
    vi.stubGlobal("fetch", fetch);

    await expect(getIntegrationStatuses()).resolves.toEqual([
      {
        id: "claude-desktop",
        name: "Claude",
        description: "Use Ollama models in Claude Desktop",
        installed: true,
      },
      {
        id: "opencode",
        name: "OpenCode",
        description: "Open-source coding agent",
        command: "ollama launch opencode",
      },
    ]);
    expect(fetch).toHaveBeenCalledWith(
      "http://127.0.0.1:3001/api/v1/integrations",
    );
  });
});

describe("getClaudeDesktopAvailableModels", () => {
  afterEach(() => {
    listModels.mockReset();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("returns installed local models while pruning remote entries", async () => {
    listModels.mockResolvedValue({
      models: [
        { name: "llama3.2:latest", digest: "local" },
        {
          name: "remote-placeholder",
          digest: "remote",
          remote_host: "https://ollama.com",
        },
      ],
    });
    const fetch = vi.fn();
    vi.stubGlobal("fetch", fetch);

    const models = await getClaudeDesktopAvailableModels();

    expect(models.map((model) => model.model)).toEqual(["llama3.2"]);
    expect(fetch).not.toHaveBeenCalled();
  });

  it("does not request cloud models when they are unavailable to the user", async () => {
    listModels.mockResolvedValue({
      models: [
        { name: "qwen3:8b", digest: "local" },
        { name: "deepseek-v4-flash:cloud", digest: "cached-cloud" },
        { name: "gemma4:31b-cloud", digest: "legacy-cached-cloud" },
      ],
    });
    const fetch = vi.fn();
    vi.stubGlobal("fetch", fetch);

    const models = await getClaudeDesktopAvailableModels();

    expect(models.map((model) => model.model)).toEqual(["qwen3:8b"]);
    expect(fetch).not.toHaveBeenCalled();
  });

  it("loads the account cloud list in parallel when Cloud is available", async () => {
    listModels.mockResolvedValue({
      models: [{ name: "qwen3:8b", digest: "local" }],
    });
    const fetch = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          models: [
            { name: "glm-5.2", digest: "cloud" },
            { name: "gemma4:31b-cloud", digest: "legacy-cloud" },
            { name: "qwen3:8b", digest: "cloud-duplicate" },
          ],
        }),
      ),
    );
    vi.stubGlobal("fetch", fetch);

    const models = await getClaudeDesktopAvailableModels(true);

    expect(models.map((model) => model.model)).toEqual([
      "qwen3:8b",
      "glm-5.2:cloud",
      "gemma4:31b-cloud",
    ]);
    expect(fetch).toHaveBeenCalledWith(
      "http://127.0.0.1:3001/api/v1/models/cloud",
    );
  });

  it("keeps local models when the account cloud list fails", async () => {
    listModels.mockResolvedValue({
      models: [{ name: "qwen3:8b", digest: "local" }],
    });
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("offline")));

    const models = await getClaudeDesktopAvailableModels(true);

    expect(models.map((model) => model.model)).toEqual(["qwen3:8b"]);
  });
});

describe("desktop update API", () => {
  it("parses the manual-only settings policy", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            settings: {},
            manualUpdatesOnly: true,
            updateReady: true,
            updateVersion: "v0.32.5",
            updateBuildVersion: "32.5.1",
            updateSource: "mlx-preview",
            updateChannel: "preview",
            updateReleaseUrl: "https://github.com/pd95/ollama/releases",
          }),
          { status: 200 },
        ),
      ),
    );

    await expect(getSettings()).resolves.toMatchObject({
      manualUpdatesOnly: true,
      updateReady: true,
      updateVersion: "v0.32.5",
      updateBuildVersion: "32.5.1",
      updateSource: "mlx-preview",
      updateChannel: "preview",
      updateReleaseUrl: "https://github.com/pd95/ollama/releases",
    });
  });

  it("requests installation of a staged update", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue(
        new Response('{"status":"cancelled"}', { status: 200 }),
      );
    vi.stubGlobal("fetch", fetchMock);

    await expect(installUpdate()).resolves.toEqual({ status: "cancelled" });
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining("/api/v1/update/install"),
      { method: "POST" },
    );
  });

  it("qualifies update checks and installation by source", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response('{"status":"up_to_date","source":"official"}', {
          status: 200,
        }),
      )
      .mockResolvedValueOnce(
        new Response('{"status":"started"}', { status: 200 }),
      );
    vi.stubGlobal("fetch", fetchMock);

    await expect(checkForUpdates("official")).resolves.toMatchObject({
      status: "up_to_date",
      source: "official",
    });
    await expect(installUpdate("official")).resolves.toEqual({
      status: "started",
    });
    for (const [, request] of fetchMock.mock.calls) {
      expect(request).toMatchObject({
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source: "official" }),
      });
    }
  });

  it.each([
    { status: "up_to_date" as const },
    { status: "ready" as const, version: "v0.32.5" },
  ])("parses $status update results", async (result) => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(
          new Response(JSON.stringify(result), { status: 200 }),
        ),
    );

    await expect(checkForUpdates()).resolves.toEqual(result);
  });

  it("surfaces a useful backend error", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(
          new Response(
            JSON.stringify({ error: "signature verification failed" }),
            { status: 500 },
          ),
        ),
    );

    await expect(checkForUpdates()).rejects.toThrow(
      "signature verification failed",
    );
  });
});

describe("model thinking discovery and transport", () => {
  afterEach(() => {
    showModel.mockReset();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("preserves backend thinking values for a custom model name", async () => {
    const thinking = { values: [false, "low", "xhigh"], default: "xhigh" };
    const fetch = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          capabilities: ["thinking"],
          thinking,
          renderer: "apertus1p5",
        }),
      ),
    );
    vi.stubGlobal("fetch", fetch);
    const metadata = await getModelCapabilities("my-alias");
    expect(metadata.thinking).toEqual(thinking);
    expect(metadata.renderer).toBe("apertus1p5");
    expect(fetch).toHaveBeenCalledWith(
      "http://127.0.0.1:3001/api/show",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ model: "my-alias" }),
        signal: expect.any(AbortSignal),
      }),
    );
  });

  it("does not invent metadata when discovery fails", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(new Response("not downloaded", { status: 404 })),
    );
    await expect(getModelCapabilities("unknown")).rejects.toThrow("404");
  });

  it.each([false, true, "xhigh", "none", undefined])(
    "preserves %s in the desktop chat request",
    async (think) => {
      const fetch = vi.fn().mockResolvedValue(new Response(""));
      vi.stubGlobal("fetch", fetch);
      const stream = sendMessage(
        "new",
        "Hello",
        { model: "my-alias" } as never,
        undefined,
        undefined,
        undefined,
        false,
        false,
        false,
        think,
      );
      for await (const _event of stream) {
        /* consume the request */
      }
      const body = JSON.parse(fetch.mock.calls[0][1].body);
      expect(body.think).toBe(think);
      expect(Object.hasOwn(body, "think")).toBe(think !== undefined);
    },
  );
});

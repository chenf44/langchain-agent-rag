/* 知屿 · Vanilla, same-origin, no rendered model HTML. The only credentials the page can
   hold are a visitor's own provider keys (one for answers, one for embeddings), each kept
   in memory unless they tick 「记住」. The
   in-browser model runtime is a same-origin module, imported only when it is chosen. */
(() => {
  'use strict';

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
  const byId = id => document.getElementById(id);
  const labels = { agent: 'Agent', rag: 'RAG', search: '本地检索' };
  const retrievalLabels = { bm25: '关键词检索', vector: '向量检索', hybrid: '混合检索' };
  const viewLabels = { workspace: '问答工作台', library: '文档资料库', settings: '连接与设置' };
  const requiredTool = { name: 'search_knowledge', label: '检索知识库', description: '按问题检索相关片段', required: true };
  const state = {
    view: 'workspace', status: null, statusError: '', statusLoading: true,
    documents: [], documentsLoaded: false, documentsLoading: false, documentsError: '',
    statusRequest: 0, documentsRequest: 0,
    mode: 'search', modeTouched: false, defaultModeChosen: false, retrieval: 'bm25', retrievalTouched: false,
    scope: 'all', selectedDocuments: new Set(), enabledTools: new Set(), knownTools: new Set(),
    // Metadata filter. `facets` is what the server lists; `filter` is what the visitor
    // chose: folded key → { key, values: Map(folded value → value) }. A choice is only
    // ever removed by the visitor. `filterMatch` holds the ids the server says match
    // (null while unknown), so the preview uses the server's own matching rules.
    facets: [], facetTotals: { keys: 0, documents: 0, without: 0 }, facetsRequest: 0,
    filter: new Map(), filterMatch: null, filterNote: '', filterRequest: 0,
    turns: [], nextTurnId: 1, inFlight: null, configOpen: false,
    uploads: [], nextUploadId: 1, uploadRunning: false, seedBusy: false,
    previewRequest: 0, previewController: null,
    confirmAction: null, confirmBusy: false,
    user: null, authRequired: true,
    // Which model writes Agent/RAG answers: 'server', 'browser' (WebLLM in this tab),
    // 'visitor' (own API key) or '' (none).
    answerModel: '', answerModelTouched: false,
    visitor: { provider: 'openai', apiKey: '', model: '', remember: false },
    // Which embedder Vector/Hybrid retrieval uses: 'none', 'server', or
    // 'visitor:<provider>:<model>' (an allowlisted model paid with the visitor's own key).
    embeddingModel: 'none', embeddingModelTouched: false,
    embedding: { provider: 'openai', apiKey: '', remember: false },
    // phase: idle → loading → ready, or unsupported / failed. `support` is the WebGPU probe.
    browser: { phase: 'idle', support: null, progress: 0, detail: '', error: '', engine: null, modelId: '', attempt: 0 },
  };
  const dialogTriggers = new Map();
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined && text !== null) element.textContent = String(text);
    return element;
  }

  function icon(name, className = '') {
    const element = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    element.setAttribute('class', `icon ${className}`.trim());
    element.setAttribute('aria-hidden', 'true');
    const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
    use.setAttribute('href', `#i-${name}`);
    element.append(use);
    return element;
  }

  function button(text, className, action, iconName) {
    const element = node('button', className);
    element.type = 'button';
    if (iconName) element.append(icon(iconName));
    element.append(node('span', '', text));
    if (action) element.addEventListener('click', action);
    return element;
  }

  function iconButton(label, iconName, action, className = '') {
    const element = button('', `icon-button ${className}`.trim(), action, iconName);
    element.setAttribute('aria-label', label);
    element.title = label;
    return element;
  }

  function text(value, fallback = '') {
    return typeof value === 'string' ? value : fallback;
  }

  function nonnegative(value, fallback = 0) {
    return Number.isFinite(Number(value)) && Number(value) >= 0 ? Number(value) : fallback;
  }

  function assign(id, value) { byId(id).textContent = String(value); }
  function pluralCount(value) { return Math.floor(nonnegative(value)).toLocaleString('zh-CN'); }
  function currentChatProvider() {
    const status = state.status;
    // Older status responses predate provider selection and always used DeepSeek.
    const name = status?.chat_provider === 'openai' ? 'openai' : 'deepseek';
    const openai = name === 'openai';
    return {
      name,
      label: text(status?.provider_label).trim() || (openai ? 'OpenAI' : 'DeepSeek'),
      keyEnv: text(status?.api_key_env).trim() || (openai ? 'OPENAI_API_KEY' : 'DEEPSEEK_API_KEY'),
      defaultModel: openai ? 'gpt-6.1-terra' : 'deepseek-flash',
    };
  }
  function modelConfigExample(provider) {
    // Only public defaults and placeholders are rendered; no credential values are requested.
    return provider.name === 'openai'
      ? 'CHAT_PROVIDER=openai\nOPENAI_API_KEY=your_api_key_here\nOPENAI_BASE_URL=https://api.openai.com/v1\nOPENAI_MODEL=gpt-6.1-terra\nOPENAI_REASONING_EFFORT=low'
      : 'CHAT_PROVIDER=deepseek\nDEEPSEEK_API_KEY=your_api_key_here\nDEEPSEEK_BASE_URL=https://api.deepseek.com\nDEEPSEEK_MODEL=deepseek-flash';
  }

  // ---- Answer model: the server's, one in this browser, or the visitor's own key ----
  // The one place a remembered key lives in this browser; removed when the box is
  // unticked, on sign-out, or when the server no longer offers the feature.
  const VISITOR_KEY_STORAGE = 'zhiyu.visitor-api-key';
  const visitorKeyPattern = /^[\x21-\x7e]{8,256}$/;
  const visitorModelPattern = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$/;

  function visitorProviders() {
    const offered = state.status?.visitor_keys;
    if (!offered || offered.enabled !== true || !Array.isArray(offered.providers)) return [];
    return offered.providers.filter(item => item && typeof item.name === 'string' && typeof item.label === 'string');
  }
  function visitorProvider() {
    const providers = visitorProviders();
    return providers.find(item => item.name === state.visitor.provider) || providers[0] || null;
  }
  function answerModelOptions() {
    const options = [];
    if (state.status?.model_configured) {
      const provider = currentChatProvider();
      options.push({ value: 'server', label: '服务器模型', detail: `${provider.label} · ${text(state.status.model) || provider.defaultModel}` });
    }
    if (browserModel()) options.push({ value: 'browser', label: '浏览器模型', detail: text(browserModel().label) });
    if (visitorProviders().length) {
      options.push({ value: 'visitor', label: '使用我的 API Key', detail: visitorProviders().map(item => item.label).join(' / ') });
    }
    return options;
  }

  // ---- The open model that runs in this tab (WebLLM over WebGPU) ----
  function browserModel() {
    const offered = state.status?.browser_model;
    return offered && offered.enabled === true && typeof offered.model_id === 'string' && typeof offered.runtime === 'string' ? offered : null;
  }
  async function probeWebGPU() {
    // navigator.gpu can exist without a usable adapter (no GPU, blocklisted driver).
    if (!window.isSecureContext || !navigator.gpu) return { ok: false };
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      return adapter ? { ok: true, f16: adapter.features.has('shader-f16') } : { ok: false };
    } catch { return { ok: false }; }
  }
  const webgpuAdvice = '请使用较新的桌面版 Chrome 或 Edge，并确认已开启硬件加速；也可以改用其他回答模型，或使用「本地检索」。';
  function browserModelProblem() {
    const browser = state.browser;
    if (browser.support && !browser.support.ok) return `这个浏览器没有可用的 WebGPU，无法运行浏览器模型。${webgpuAdvice}`;
    if (browser.phase === 'ready') return '';
    if (browser.phase === 'loading') return '浏览器模型还在下载或加载，进度见「回答模型」，请稍候。';
    return '请先在「回答模型」中点击「下载并加载模型」（首次约 1 GB）。';
  }
  function describeBrowserModelError(error) {
    const name = text(error?.name);
    const message = text(error?.message);
    if (name === 'QuotaExceededError') return '浏览器的存储空间不足，无法缓存模型（约 1 GB）。请清理空间后重试。';
    if (name === 'DeviceLostError' || /device was lost|out of memory/i.test(message)) return '显存不足或 GPU 设备丢失，模型没有加载成功。请关闭其他占用显卡的页面后重试。';
    if (name === 'TypeError' && /fetch|network|import/i.test(message)) return '下载失败：无法取得运行时或模型文件（huggingface.co、raw.githubusercontent.com）。请检查网络后重试；已下载的部分会保留在浏览器缓存中。';
    return `加载失败（${name || '未知错误'}）。请重试；如果反复失败，请改用其他回答模型。`;
  }
  function renderBrowserModel() {
    renderStatus();
    const panel = byId('browser-model-panel');
    const config = browserModel();
    panel.hidden = state.answerModel !== 'browser' || !config;
    if (panel.hidden) return;
    const browser = state.browser;
    const unsupported = Boolean(browser.support && !browser.support.ok);
    const percent = Math.floor(browser.progress * 100);
    const status = unsupported ? `无法使用：这个浏览器没有可用的 WebGPU。${webgpuAdvice}`
      : browser.phase === 'ready' ? `已就绪 · ${browser.modelId}`
      : browser.phase === 'loading' ? `正在下载并加载 · ${percent}%`
      : browser.phase === 'failed' ? browser.error
      : `尚未加载 · ${text(config.label)}`;
    assign('browser-model-status', status);
    byId('browser-model-status').classList.toggle('is-error', unsupported || browser.phase === 'failed');
    const track = byId('browser-model-progress');
    track.hidden = browser.phase !== 'loading';
    track.setAttribute('aria-valuenow', String(percent));
    byId('browser-model-progress-bar').style.width = `${percent}%`;
    // The runtime's own progress line (English) is shown as plain text for diagnosis.
    const detail = byId('browser-model-detail');
    detail.hidden = browser.phase !== 'loading' || !browser.detail;
    detail.textContent = browser.detail;
    const load = byId('browser-model-load');
    load.hidden = unsupported || browser.phase === 'loading' || browser.phase === 'ready';
    load.textContent = browser.phase === 'failed' ? '重试' : '下载并加载模型';
    $('.browser-model-actions', panel).hidden = unsupported;
    byId('browser-model-cancel').hidden = browser.phase !== 'loading';
    byId('browser-model-unload').hidden = browser.phase !== 'ready';
    byId('browser-model-unload').disabled = Boolean(state.inFlight);
  }
  function browserModelChanged() {
    renderBrowserModel();
    renderMode();
    updateComposer();
  }
  async function loadBrowserModel() {
    const config = browserModel();
    const browser = state.browser;
    if (!config || browser.phase === 'loading' || browser.phase === 'ready') return;
    const attempt = ++browser.attempt;
    Object.assign(browser, { phase: 'loading', progress: 0, detail: '正在载入运行时…', error: '', engine: null });
    hideComposerError();
    browserModelChanged();
    announce('开始下载并加载浏览器模型，首次约 1 GB。');
    try {
      browser.support = await probeWebGPU();
      if (attempt !== browser.attempt) return;
      if (!browser.support.ok) {
        browser.phase = 'unsupported';
        return;
      }
      // Same-origin module, fetched only now: other visitors never download it.
      const runtime = await import(config.runtime);
      if (attempt !== browser.attempt) return;
      const engine = new runtime.MLCEngine({
        initProgressCallback: report => {
          if (attempt !== browser.attempt) return;
          const progress = Number(report?.progress);
          browser.progress = Number.isFinite(progress) ? Math.min(1, Math.max(0, progress)) : browser.progress;
          browser.detail = text(report?.text).slice(0, 300);
          renderBrowserModel();
        },
      });
      browser.engine = engine;
      const modelId = browser.support.f16 || !text(config.fallback_model_id) ? config.model_id : config.fallback_model_id;
      await engine.reload(modelId);
      // reload() also returns normally when unload() aborted it, so check who is current.
      if (attempt !== browser.attempt) return;
      Object.assign(browser, { phase: 'ready', progress: 1, modelId });
      announce('浏览器模型已就绪，可以用 RAG 提问。');
    } catch (error) {
      if (attempt !== browser.attempt) return;
      if (/compatible GPU|WebGPU/i.test(text(error?.message)) && !/shader-f16/i.test(text(error?.message))) {
        Object.assign(browser, { phase: 'unsupported', support: { ok: false }, engine: null });
      } else {
        Object.assign(browser, { phase: 'failed', engine: null, error: describeBrowserModelError(error) });
      }
    } finally {
      if (attempt === browser.attempt) browserModelChanged();
    }
  }
  function releaseBrowserModel(message) {
    // Covers both "cancel the download" and "unload a ready model".
    const browser = state.browser;
    if (state.inFlight?.generating) return;
    const engine = browser.engine;
    browser.attempt++;
    Object.assign(browser, { phase: 'idle', progress: 0, detail: '', error: '', engine: null, modelId: '' });
    Promise.resolve().then(() => engine?.unload()).catch(() => {});
    browserModelChanged();
    announce(message);
  }
  // Mirrors the server's citation check for an answer the server never sees, using the
  // wording it supplied with the prompt.
  function finalizeBrowserAnswer(answer, retrieved, notes) {
    const prompt = retrieved.browser_prompt;
    const valid = new Set(Array.isArray(prompt.included_sources) ? prompt.included_sources : []);
    const cited = new Set();
    const warnings = retrieved.warnings.filter(warning => typeof warning === 'string').concat(notes);
    let unknown = false;
    let content = answer.trim().replace(/\[(S\d+)\]/g, (match, id) => {
      if (valid.has(id)) { cited.add(id); return match; }
      unknown = true;
      return text(prompt.unverified_marker, '[来源未验证]');
    });
    if (!content) {
      content = '浏览器模型没有生成可用的回答，请重试，或改用其他回答模型。';
      warnings.push('模型返回了空文本。');
    }
    if (unknown) warnings.push(text(prompt.unknown_citation_warning));
    if (!cited.size) warnings.push(text(prompt.uncited_warning));
    return {
      answer: content,
      warnings: warnings.filter(Boolean),
      sources: retrieved.sources.map(source => source && typeof source === 'object' ? { ...source, cited: cited.has(source.id) } : source),
    };
  }
  async function generateInBrowser(turn, retrieved, requestState) {
    const prompt = retrieved.browser_prompt;
    const engine = state.browser.engine;
    if (!engine || state.browser.phase !== 'ready') throw new Error('浏览器模型已被卸载，这次没有生成回答。请重新加载模型后再试。');
    if (!Array.isArray(prompt.messages)) throw new Error('服务器返回的提示格式不完整，无法在浏览器中生成回答。');
    requestState.generating = true;
    requestState.stopGeneration = () => { requestState.stopped = true; engine.interruptGenerate(); };
    turn.streamText = '';
    renderTurn(turn);
    announce('检索已完成，浏览器模型正在生成回答。');
    let answer = '';
    let finish = '';
    let usage = null;
    try {
      const stream = await engine.chat.completions.create({
        messages: prompt.messages.map(item => ({ role: text(item?.role), content: text(item?.content) })),
        stream: true,
        stream_options: { include_usage: true },
        max_tokens: nonnegative(prompt.max_tokens, 640) || 640,
        temperature: nonnegative(prompt.temperature, 0.2),
      });
      for await (const chunk of stream) {
        // The runtime clears a pending interrupt when a generation starts, so a stop
        // clicked during prompt processing is repeated until it takes effect.
        if (requestState.stopped) engine.interruptGenerate();
        const choice = Array.isArray(chunk?.choices) ? chunk.choices[0] : null;
        const delta = text(choice?.delta?.content);
        if (delta) {
          answer += delta;
          turn.streamText = answer;
          const live = byId(`turn-${turn.id}-stream`);
          if (live) live.textContent = answer;
        }
        if (choice?.finish_reason) finish = text(choice.finish_reason);
        if (chunk?.usage) usage = chunk.usage;
      }
    } catch (error) {
      if (text(error?.name) === 'ContextWindowSizeExceededError') throw new Error('问题和检索到的片段超出了浏览器模型的上下文窗口，没有生成回答。请调小「返回片段数」或缩短问题后重试。');
      throw new Error(`浏览器模型在生成时出错（${text(error?.name) || '未知错误'}）。可以重试；若反复出现，请卸载后重新加载模型。`);
    } finally {
      requestState.generating = false;
      requestState.stopGeneration = null;
      turn.streamText = undefined;
    }
    const notes = [];
    if (finish === 'abort' || (requestState.stopped && finish !== 'stop')) notes.push('已手动停止生成，以下回答不完整。');
    else if (finish === 'length') notes.push('回答达到了长度上限，可能没有写完。');
    const result = finalizeBrowserAnswer(answer, retrieved, notes);
    const tokens = usage && Number.isFinite(Number(usage.prompt_tokens)) && Number.isFinite(Number(usage.completion_tokens))
      ? { input_tokens: Number(usage.prompt_tokens), output_tokens: Number(usage.completion_tokens) } : {};
    return { ...retrieved, ...result, mode: 'rag', model: state.browser.modelId, usage: tokens, duration_ms: Date.now() - requestState.started, browser_prompt: null };
  }
  function forgetVisitorKey() {
    try { window.localStorage.removeItem(VISITOR_KEY_STORAGE); } catch { /* storage unavailable */ }
  }
  function persistVisitorKey() {
    const visitor = state.visitor;
    if (!visitor.remember || !visitor.apiKey) { forgetVisitorKey(); return; }
    try {
      window.localStorage.setItem(VISITOR_KEY_STORAGE, JSON.stringify({ provider: visitor.provider, api_key: visitor.apiKey, model: visitor.model }));
    } catch {
      visitor.remember = false;
      toast('这个浏览器不允许保存，密钥只保留在本页内存中。', true);
    }
  }
  function restoreVisitorKey() {
    let saved;
    try { saved = JSON.parse(window.localStorage.getItem(VISITOR_KEY_STORAGE) || 'null'); } catch { saved = null; }
    if (!saved || typeof saved.provider !== 'string' || typeof saved.api_key !== 'string' || !visitorKeyPattern.test(saved.api_key)) {
      if (saved !== null) forgetVisitorKey();
      return;
    }
    state.visitor = { provider: saved.provider, apiKey: saved.api_key, model: visitorModelPattern.test(text(saved.model)) ? saved.model : '', remember: true };
  }
  function visitorKeyProblem() {
    const provider = visitorProvider();
    if (!provider) return '此实例没有开启「使用我的 API Key」。';
    if (!state.visitor.apiKey) return `请先在「回答模型」中填写你的 ${provider.label} API Key。`;
    if (!visitorKeyPattern.test(state.visitor.apiKey)) return 'API Key 格式不正确：应为 8–256 个不含空格的英文字符，请重新粘贴。';
    if (state.visitor.model && !visitorModelPattern.test(state.visitor.model)) return '模型名称只能包含字母、数字和 . _ : -，最长 64 个字符；留空则使用默认模型。';
    return '';
  }
  // What answers Agent and RAG questions in this session; null when nothing is selected.
  // Every status text reads this, so the status row and the settings page agree.
  function sessionAnswerModel() {
    if (state.answerModel === 'visitor' && visitorProviders().length) {
      const provider = visitorProvider();
      const ready = !visitorKeyProblem();
      const model = state.visitor.model || text(provider.default_model) || '默认模型';
      const pending = state.visitor.apiKey ? '格式不正确' : '待填写';
      return {
        kind: 'visitor',
        ready,
        name: ready ? `我的 ${provider.label} API Key · ${model}` : `我的 ${provider.label} API Key · ${pending}`,
        title: ready ? `我的 ${provider.label} API Key · ${model}` : `我的 ${provider.label} API Key ${pending}`,
        detail: ready ? '密钥随每次提问发送 · 未验证连接或额度' : '填写后可用 Agent 与 RAG · 本地检索可用',
        badge: ready ? '我的 API Key · 未验证' : `我的 API Key ${pending}`,
        description: `本次会话的 Agent 与 RAG 使用你自己的 ${provider.label} API Key`,
      };
    }
    if (state.answerModel === 'browser' && browserModel()) {
      const label = text(browserModel().label) || '开源模型';
      const phase = state.browser.phase;
      const ready = phase === 'ready';
      const pending = { loading: '正在加载', failed: '加载失败', unsupported: '此浏览器不支持' }[phase] || '尚未加载';
      return {
        kind: 'browser',
        ready,
        name: ready ? `浏览器模型 · ${label}` : `浏览器模型 · ${pending}`,
        title: ready ? `浏览器模型 · ${label}` : `浏览器模型 · ${pending}`,
        detail: ready ? '在你的浏览器里生成回答 · 仅支持 RAG' : '加载后可用 RAG · 本地检索可用',
        badge: ready ? '浏览器模型 · 已加载' : `浏览器模型 · ${pending}`,
        description: '本次会话的 RAG 回答由你浏览器里的模型生成',
      };
    }
    if (state.answerModel === 'server' && state.status?.model_configured) {
      const provider = currentChatProvider();
      return { kind: 'server', ready: true, name: `服务器模型 · ${provider.label} ${text(state.status.model) || provider.defaultModel}` };
    }
    return null;
  }
  // Why the selected answer model cannot be used right now; '' when it is ready.
  function answerModelProblem() {
    if (state.answerModel === 'server' && state.status?.model_configured) return '';
    if (state.answerModel === 'browser') return browserModelProblem();
    if (state.answerModel === 'visitor') return visitorKeyProblem();
    // Which variable is missing on the server is the administrator's business.
    const provider = currentChatProvider();
    return isAdmin()
      ? `服务器尚未配置 ${provider.keyEnv}（${provider.label}），此实例也没有开启其他回答模型。`
      : '此实例没有配置回答模型，目前只能使用本地检索。';
  }
  function chooseAnswerModel() {
    const options = answerModelOptions().map(option => option.value);
    const previous = state.answerModel;
    if (options.includes(previous)) return;
    // The server's model when it has one; otherwise the browser model if this browser
    // can run it, then the visitor's own key. A choice the user made is only replaced
    // when the server stops offering it, and never silently.
    const runnable = options.filter(value => value !== 'browser' || state.browser.support?.ok);
    state.answerModel = runnable[0] || options[0] || '';
    if (!modeAvailable(state.mode)) state.mode = 'rag';
    if (state.answerModelTouched && previous) {
      toast(options.length ? '之前选择的回答模型已不可用，已改用列表中的第一项，请确认。' : '之前选择的回答模型已不可用；当前只能使用本地检索。', true);
    }
    state.answerModelTouched = false;
  }
  function setAnswerModel(value) {
    if (state.inFlight || !answerModelOptions().some(option => option.value === value)) return;
    state.answerModel = value;
    state.answerModelTouched = true;
    hideComposerError();
    if (value === 'browser' && state.mode === 'agent') {
      state.mode = 'rag';
      state.modeTouched = true;
      toast('浏览器模型只支持 RAG，已从 Agent 切换到 RAG。');
    }
    renderAnswerModel();
    renderStatus();
    renderMode();
    renderTools();
    updateComposer();
  }
  function renderAnswerModel() {
    const select = byId('answer-model');
    const options = answerModelOptions();
    select.replaceChildren();
    if (!options.length) {
      const empty = node('option', '', state.status ? '无 · 仅本地检索可用' : '正在读取…');
      empty.value = '';
      select.append(empty);
    }
    options.forEach(item => {
      const option = node('option', '', item.label);
      option.value = item.value;
      select.append(option);
    });
    select.value = state.answerModel;
    select.disabled = Boolean(state.inFlight) || !options.length;
    renderBrowserModel();
    const chosen = options.find(item => item.value === state.answerModel);
    const help = {
      server: `${chosen?.detail}，由服务器配置。`,
      browser: `${chosen?.detail}，在你的浏览器里生成回答；仅支持 RAG。`,
      visitor: '用你自己的账户生成回答，Agent 与 RAG 都可用。',
    };
    assign('answer-model-help', help[state.answerModel] || (state.status
      ? 'Agent 与 RAG 需要回答模型；此实例目前只提供本地检索。'
      : 'Agent 与 RAG 由这里选择的模型生成回答。'));
    const form = byId('visitor-key-form');
    const providers = visitorProviders();
    form.hidden = state.answerModel !== 'visitor' || !providers.length;
    if (form.hidden) return;
    const provider = visitorProvider();
    state.visitor.provider = provider.name;
    const providerSelect = byId('visitor-provider');
    providerSelect.replaceChildren();
    providers.forEach(item => {
      const option = node('option', '', item.label);
      option.value = item.name;
      providerSelect.append(option);
    });
    providerSelect.value = provider.name;
    // Assign only when different so typing is never interrupted by a re-render.
    const keyInput = byId('visitor-api-key');
    if (keyInput.value !== state.visitor.apiKey) keyInput.value = state.visitor.apiKey;
    keyInput.placeholder = `粘贴你自己的 ${provider.label} API Key`;
    const modelInput = byId('visitor-model');
    if (modelInput.value !== state.visitor.model) modelInput.value = state.visitor.model;
    modelInput.placeholder = text(provider.default_model) ? `留空使用 ${provider.default_model}` : '留空使用默认模型';
    byId('visitor-remember').checked = state.visitor.remember;
    [providerSelect, keyInput, modelInput, byId('visitor-remember')].forEach(element => { element.disabled = Boolean(state.inFlight); });
    renderVisitorKeyError();
  }
  function renderVisitorKeyError(force = false) {
    // Stay quiet while the field is still empty; complain about a malformed value at once.
    const problem = state.answerModel === 'visitor' && (force || state.visitor.apiKey) ? visitorKeyProblem() : '';
    const element = byId('visitor-key-error');
    element.textContent = problem;
    element.hidden = !problem;
  }
  function visitorFieldChanged() {
    // Pasted keys often carry a trailing newline or space.
    state.visitor.apiKey = byId('visitor-api-key').value.trim();
    state.visitor.model = byId('visitor-model').value.trim();
    state.visitor.remember = byId('visitor-remember').checked;
    persistVisitorKey();
    byId('visitor-remember').checked = state.visitor.remember;
    hideComposerError();
    renderVisitorKeyError();
    renderStatus();
    renderMode();
  }
  function visitorProviderChanged() {
    // A key belongs to one provider: never carry it over to the other one.
    state.visitor = { ...state.visitor, provider: byId('visitor-provider').value, apiKey: '', model: '' };
    persistVisitorKey();
    hideComposerError();
    renderAnswerModel();
    renderStatus();
    renderMode();
    byId('visitor-api-key').focus();
  }

  // ---- Vector model: none, the server's, or an allowlisted model with the visitor's key ----
  // A separately typed embedding key has its own storage entry, removed when the box is
  // unticked, on sign-out, or when the server no longer offers the feature.
  const EMBEDDING_KEY_STORAGE = 'zhiyu.visitor-embedding-key';
  const noEmbedding = { value: 'none', kind: 'none', label: '不使用' };

  function embeddingProviders() {
    const offered = state.status?.embedding_models?.visitor;
    if (!offered || offered.enabled !== true || !Array.isArray(offered.providers)) return [];
    return offered.providers.filter(item => item && typeof item.name === 'string' && typeof item.label === 'string' && Array.isArray(item.models));
  }
  function embeddingOptions() {
    const options = [noEmbedding];
    const provider = text(state.status?.embedding_provider, 'none');
    if (state.status && provider !== 'none') {
      const model = text(state.status.embedding_models?.server?.model);
      options.push({ value: 'server', kind: 'server', model, label: '服务器向量模型' });
    }
    embeddingProviders().forEach(item => item.models.filter(model => typeof model === 'string').forEach(model => {
      // The closed select is narrow: the option is the model name alone, and the list
      // groups it under whose key pays for it.
      options.push({ value: `visitor:${item.name}:${model}`, kind: 'visitor', provider: item, model, label: model, group: `用我的 ${item.label} API Key` });
    }));
    return options;
  }
  function embeddingChoice() {
    return embeddingOptions().find(option => option.value === state.embeddingModel) || noEmbedding;
  }
  // A key typed for answers also serves embeddings when it belongs to the same provider;
  // a key of any other provider is never sent to an embedding endpoint.
  function embeddingKeyReused(choice = embeddingChoice()) {
    return choice.kind === 'visitor' && state.answerModel === 'visitor' && visitorProviders().length > 0
      && state.visitor.provider === choice.provider.name && visitorKeyPattern.test(state.visitor.apiKey);
  }
  function embeddingApiKey(choice = embeddingChoice()) {
    return embeddingKeyReused(choice) ? state.visitor.apiKey : state.embedding.apiKey;
  }
  // Why the selected vector model cannot be used right now; '' when it is ready.
  function embeddingKeyProblem() {
    const choice = embeddingChoice();
    if (choice.kind !== 'visitor' || embeddingKeyReused(choice)) return '';
    if (!state.embedding.apiKey) return `请先在「向量模型」中填写你的 ${choice.provider.label} API Key。`;
    if (!visitorKeyPattern.test(state.embedding.apiKey)) return 'API Key 格式不正确：应为 8–256 个不含空格的英文字符，请重新粘贴。';
    return '';
  }
  // The embedder of this session, for every text that describes vector retrieval.
  function sessionEmbedding() {
    const choice = embeddingChoice();
    const unused = state.retrieval === 'bm25' ? ' · 当前为关键词检索，未使用' : '';
    if (choice.kind === 'visitor') {
      const label = `${choice.provider.label} ${choice.model}`;
      const ready = !embeddingKeyProblem();
      const key = embeddingKeyReused(choice) ? '沿用回答模型的 API Key' : '我的 API Key';
      return { kind: 'visitor', ready, label, source: `${label} · ${key}`, name: ready ? `${label} · ${key}${unused}` : `${label} · API Key 待填写` };
    }
    if (choice.kind === 'server') {
      const label = choice.model ? `服务器向量模型 ${choice.model}` : '服务器向量模型';
      return { kind: 'server', ready: true, label, source: label, name: `${label}${unused}` };
    }
    return { kind: 'none', ready: true, label: '', source: '', name: '不使用向量模型 · 仅关键词检索' };
  }
  function approximateChars(value) {
    const count = Math.floor(nonnegative(value));
    return count >= 10000 ? `${(count / 10000).toFixed(count >= 100000 ? 0 : 1)} 万字` : `${pluralCount(count)} 字`;
  }
  function forgetEmbeddingKey() {
    try { window.localStorage.removeItem(EMBEDDING_KEY_STORAGE); } catch { /* storage unavailable */ }
  }
  function persistEmbeddingKey() {
    const embedding = state.embedding;
    if (!embedding.remember || !embedding.apiKey) { forgetEmbeddingKey(); return; }
    try {
      window.localStorage.setItem(EMBEDDING_KEY_STORAGE, JSON.stringify({ provider: embedding.provider, api_key: embedding.apiKey }));
    } catch {
      embedding.remember = false;
      toast('这个浏览器不允许保存，密钥只保留在本页内存中。', true);
    }
  }
  function restoreEmbeddingKey() {
    let saved;
    try { saved = JSON.parse(window.localStorage.getItem(EMBEDDING_KEY_STORAGE) || 'null'); } catch { saved = null; }
    if (!saved || typeof saved.provider !== 'string' || typeof saved.api_key !== 'string' || !visitorKeyPattern.test(saved.api_key)) {
      if (saved !== null) forgetEmbeddingKey();
      return;
    }
    state.embedding = { provider: saved.provider, apiKey: saved.api_key, remember: true };
  }
  function chooseEmbeddingModel() {
    const values = embeddingOptions().map(option => option.value);
    if (!embeddingProviders().some(item => item.name === state.embedding.provider)) {
      // Feature turned off, or the saved key belongs to a provider no longer offered.
      forgetEmbeddingKey();
      state.embedding = { provider: embeddingProviders()[0]?.name || 'openai', apiKey: '', remember: false };
    }
    if (state.embeddingModelTouched && values.includes(state.embeddingModel)) return;
    // The server's embedder when it has one, otherwise none. A model the visitor chose is
    // only replaced when the server stops offering it, and never silently.
    const fallback = values.includes('server') ? 'server' : 'none';
    if (state.embeddingModelTouched && state.embeddingModel !== fallback) {
      toast(fallback === 'server' ? '之前选择的向量模型已不可用，已改用服务器向量模型，请确认。' : '之前选择的向量模型已不可用，已改为不使用向量模型（仅关键词检索）。', true);
    }
    state.embeddingModel = fallback;
    state.embeddingModelTouched = false;
  }
  function setEmbeddingModel(value) {
    const choice = embeddingOptions().find(option => option.value === value);
    if (state.inFlight || !choice) { renderEmbeddingModel(); return; }
    state.embeddingModel = value;
    state.embeddingModelTouched = true;
    // From here on the retrieval mode is the visitor's to set; a status refresh keeps it.
    state.retrievalTouched = true;
    if (choice.kind === 'visitor' && choice.provider.name !== state.embedding.provider) {
      // A key belongs to one provider: never carry it over to another one.
      state.embedding = { ...state.embedding, provider: choice.provider.name, apiKey: '' };
      persistEmbeddingKey();
    }
    if (!availableRetrievals().includes(state.retrieval)) {
      state.retrieval = 'bm25';
      toast('没有向量模型时只能使用关键词检索，检索方式已改回关键词检索。');
    }
    hideComposerError();
    renderRetrieval();
    renderStatus();
    renderMode();
    if (choice.kind === 'visitor' && !embeddingKeyReused(choice) && !state.embedding.apiKey) byId('embedding-api-key').focus();
  }
  function renderEmbeddingModel() {
    const select = byId('embedding-model');
    const options = embeddingOptions();
    const choice = embeddingChoice();
    select.replaceChildren();
    const groups = new Map();
    options.forEach(item => {
      const option = node('option', '', item.label);
      option.value = item.value;
      if (!item.group) { select.append(option); return; }
      if (!groups.has(item.group)) {
        const group = node('optgroup');
        group.label = item.group;
        groups.set(item.group, group);
        select.append(group);
      }
      groups.get(item.group).append(option);
    });
    select.value = choice.value;
    select.disabled = Boolean(state.inFlight) || !state.status;
    const providers = embeddingProviders();
    const help = {
      none: providers.length || options.length > 1
        ? '选择向量模型后，可使用向量检索与混合检索。'
        : '此实例没有可用的向量模型，只提供关键词检索。',
      server: `${choice.model ? `${choice.model}，` : ''}由服务器配置。`,
      visitor: choice.kind === 'visitor' ? `${choice.provider.label} ${choice.model}，用你自己的 API Key 生成向量。` : '',
    };
    assign('embedding-model-help', state.status ? help[choice.kind] : '向量检索与混合检索需要向量模型。');
    // Offered before any choice is made: what a visitor's key would be used for, and how
    // much. The summary carries the essentials; the paragraph behind it has the numbers.
    byId('embedding-cost').hidden = !providers.length;
    if (providers.length) {
      const names = providers.map(item => item.label).join(' / ');
      assign('embedding-cost-summary', `用自己的 API Key 时，文档片段会发给 ${names}，费用由你承担`);
      assign('embedding-cost-note', `你的 API Key 会被用来为知识库文本生成向量。知识库现有 ${pluralCount(state.status.documents)} 篇文档、${pluralCount(state.status.chunks)} 个片段，约 ${approximateChars(state.status.embedding_models?.library_chars)}；第一次向量检索时，检索范围内还没有向量的片段会全部发送给 ${names}（文档多时可能要重复发送同一问题几次才能完成）。生成的向量缓存在本服务器，之后选择同一模型的人直接复用。`);
    }
    // The retrieval description names the embedder and whose key pays for it.
    updateRetrievalDescription();
    const form = byId('embedding-key-form');
    form.hidden = choice.kind !== 'visitor';
    const hint = byId('embedding-mode-hint');
    hint.hidden = choice.kind === 'none' || state.retrieval !== 'bm25';
    if (!hint.hidden) hint.textContent = '已选择向量模型，但「检索方式」仍是关键词检索，提问时不会用到它；改为向量检索或混合检索后生效。';
    if (form.hidden) return;
    const label = choice.provider.label;
    const reused = embeddingKeyReused(choice);
    const reuse = byId('embedding-key-reuse');
    reuse.hidden = !reused;
    if (reused) reuse.textContent = `沿用你在「回答模型」中填写的 ${label} API Key，不需要再输入。`;
    byId('embedding-key-field').hidden = reused;
    byId('embedding-remember-label').hidden = reused;
    assign('embedding-api-key-label', `${label} API Key`);
    // Assign only when different so typing is never interrupted by a re-render.
    const keyInput = byId('embedding-api-key');
    if (keyInput.value !== state.embedding.apiKey) keyInput.value = state.embedding.apiKey;
    keyInput.placeholder = `粘贴你自己的 ${label} API Key`;
    byId('embedding-remember').checked = state.embedding.remember;
    [keyInput, byId('embedding-remember')].forEach(element => { element.disabled = Boolean(state.inFlight); });
    const others = visitorProviders().filter(item => !providers.some(offered => offered.name === item.name)).map(item => item.label);
    // The essentials stay next to the field; the full account sits behind a disclosure.
    assign('embedding-key-help', `${!reused && others.length ? `${others.join(' 和 ')} 不提供向量模型，这里需要 ${label} API Key。` : ''}密钥不保存在服务器。`);
    assign('embedding-key-more', `密钥只在使用向量检索或混合检索提问时发给本服务器，由它转交 ${label} 官方接口；服务器不保存、不记录。${reused ? '' : '不勾选「记住」时，密钥只留在本页内存，刷新即清除；勾选后保存在这个浏览器里，退出登录时删除。'}费用由你的账户承担。`);
    renderEmbeddingKeyError();
  }
  function renderEmbeddingKeyError(force = false) {
    // Stay quiet while the field is still empty; complain about a malformed value at once.
    const problem = force || state.embedding.apiKey ? embeddingKeyProblem() : '';
    const element = byId('embedding-key-error');
    element.textContent = problem;
    element.hidden = !problem;
  }
  function embeddingFieldChanged() {
    // Pasted keys often carry a trailing newline or space.
    state.embedding.apiKey = byId('embedding-api-key').value.trim();
    state.embedding.remember = byId('embedding-remember').checked;
    persistEmbeddingKey();
    byId('embedding-remember').checked = state.embedding.remember;
    hideComposerError();
    renderStatus();
    renderMode();
  }

  function currentTools() {
    const supplied = Array.isArray(state.status?.tools) ? state.status.tools.filter(tool => tool && typeof tool.name === 'string') : [];
    const tools = supplied.some(tool => tool.name === requiredTool.name) ? supplied : [requiredTool, ...supplied];
    const seen = new Set();
    return tools.filter(tool => !seen.has(tool.name) && seen.add(tool.name));
  }
  function availableRetrievals() {
    // Follows the vector model chosen for this session, not only the server's configuration.
    const embedding = embeddingChoice().kind;
    if (embedding === 'none') return ['bm25'];
    if (embedding === 'visitor') return ['bm25', 'vector', 'hybrid'];
    const modes = state.status?.retrieval_modes;
    return Array.isArray(modes) && modes.some(mode => Object.hasOwn(retrievalLabels, mode))
      ? Array.from(new Set(modes.filter(mode => Object.hasOwn(retrievalLabels, mode)))) : ['bm25'];
  }
  function documentTitle(doc) { return text(doc.title) || text(doc.name) || '未命名文档'; }
  function documentType(doc) { return text(doc.type).toLowerCase().replace(/^\./, ''); }
  function formatBytes(value) {
    const bytes = nonnegative(value);
    if (bytes < 1024) return `${Math.round(bytes)} B`;
    if (bytes < 1048576) return `${(bytes / 1024).toFixed(bytes < 10240 ? 1 : 0)} KB`;
    return `${(bytes / 1048576).toFixed(1)} MB`;
  }
  function formatDuration(value) {
    const duration = nonnegative(value);
    return duration < 1000 ? `${Math.round(duration)} ms` : `${(duration / 1000).toFixed(1)} s`;
  }
  function formatDate(value, long = false) {
    if (!value) return '—';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return '—';
    return new Intl.DateTimeFormat('zh-CN', long
      ? { year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' }
      : { year: 'numeric', month: '2-digit', day: '2-digit' }).format(date);
  }
  function formatTime(value) {
    const date = new Date(value || NaN);
    return Number.isNaN(date.getTime()) ? '' : new Intl.DateTimeFormat('zh-CN', { hour: '2-digit', minute: '2-digit', hour12: false }).format(date);
  }
  function errorMessage(error) {
    return text(error?.message) || '请求没有完成，请稍后重试。';
  }
  function announce(message) {
    byId('announcer').textContent = '';
    window.requestAnimationFrame(() => assign('announcer', message));
  }
  function toast(message, isError = false) {
    const item = node('div', `toast${isError ? ' is-error' : ''}`);
    item.setAttribute('role', isError ? 'alert' : 'status');
    item.append(icon(isError ? 'warning' : 'check'), node('p', '', message));
    const close = iconButton('关闭这条提示', 'close', () => item.remove());
    item.append(close);
    byId('toast-region').append(item);
    // Long errors can be dismissed manually; successful transient updates expire.
    if (!isError) window.setTimeout(() => item.remove(), 6500);
  }

  async function api(path, options = {}, timeoutMs = 25000) {
    // skipAuthRedirect: sign-in calls handle 401 themselves instead of reopening the login screen.
    const { skipAuthRedirect = false, ...requestOptions } = options;
    const controller = new AbortController();
    const externalSignal = options.signal;
    let timedOut = false;
    const abort = () => controller.abort();
    if (externalSignal?.aborted) controller.abort();
    else externalSignal?.addEventListener('abort', abort, { once: true });
    const timer = window.setTimeout(() => { timedOut = true; controller.abort(); }, timeoutMs);
    const headers = new Headers(options.headers || {});
    headers.set('Accept', 'application/json');
    try {
      const response = await fetch(path, { ...requestOptions, headers, credentials: 'same-origin', cache: 'no-store', signal: controller.signal });
      let result;
      try { result = await response.json(); }
      catch (parseError) {
        if (controller.signal.aborted) throw parseError;
        const error = new Error(response.ok ? '服务器返回了无法读取的数据，请刷新后重试。' : `服务器请求失败（HTTP ${response.status}），请稍后重试。`);
        error.status = response.status;
        throw error;
      }
      if (!response.ok) {
        let detail = text(result?.detail);
        if (!detail && Array.isArray(result?.detail)) detail = result.detail.map(item => text(item?.msg)).filter(Boolean).join('；');
        const error = new Error(detail || `请求未完成（HTTP ${response.status}），请检查配置后重试。`);
        error.status = response.status;
        if (response.status === 401 && !skipAuthRedirect) showLogin('登录已过期，请重新登录。');
        throw error;
      }
      return result;
    } catch (error) {
      if (timedOut) throw new Error('等待服务器超时。服务仍可能在处理该请求；请确认服务与模型配置，再重试。');
      if (externalSignal?.aborted) {
        const canceled = new Error('已停止等待。服务器仍可能完成这次请求；问题已保留，可以重试。');
        canceled.name = 'AbortError';
        throw canceled;
      }
      if (error instanceof TypeError) throw new Error('暂时无法连接服务器，请检查网络后重试。');
      throw error;
    } finally {
      window.clearTimeout(timer);
      externalSignal?.removeEventListener('abort', abort);
    }
  }

  function postJSON(path, payload, options = {}, timeoutMs) {
    return api(path, { ...options, method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }, timeoutMs);
  }

  const roleLabels = { admin: '管理员', member: '成员' };
  function isAdmin() { return state.user?.role === 'admin'; }

  function loginError(message) {
    const element = byId('login-error');
    element.textContent = message || '';
    element.hidden = !message;
  }

  async function showLogin(message = '') {
    $$('dialog[open]').forEach(dialog => dialog.close());
    document.body.classList.remove('is-booting');
    document.body.classList.add('is-signed-out');
    byId('login-screen').hidden = false;
    loginError(message);
    const username = byId('login-username');
    if (state.user && !username.value) username.value = state.user.username;
    (username.value ? byId('login-password') : username).focus();
    try {
      const authState = await api('/api/auth/state', { skipAuthRedirect: true });
      byId('login-setup').hidden = authState?.has_users !== false;
    } catch {
      byId('login-setup').hidden = true;
    }
  }

  function signedIn(user) {
    // Never show one person's conversation to the next person who signs in on this browser.
    if (state.user && state.user.id !== user.id) {
      forgetVisitorKey();
      forgetEmbeddingKey();
      window.location.reload();
      return;
    }
    if (!state.user) { restoreVisitorKey(); restoreEmbeddingKey(); }
    state.user = user;
    document.body.classList.remove('is-booting', 'is-signed-out');
    document.body.classList.toggle('is-member', !isAdmin());
    byId('login-screen').hidden = true;
    // Without sign-in there are no accounts: say what this visitor can do instead.
    const role = state.authRequired ? roleLabels[user.role] || user.role : isAdmin() ? '免登录 · 可管理文档' : '免登录 · 只读';
    assign('user-name', user.username);
    assign('user-role', role);
    assign('user-avatar', Array.from(user.username)[0]?.toUpperCase() || '知');
    byId('user-menu').setAttribute('aria-label', `当前用户：${user.username}（${role}）`);
    byId('logout-button').hidden = !state.authRequired;
    byId('user-menu').hidden = false;
    renderLibrary();
    Promise.all([loadStatus(), loadDocuments()]);
  }

  async function submitLogin(event) {
    event.preventDefault();
    const username = byId('login-username').value.trim();
    const password = byId('login-password').value;
    if (!username || !password) {
      loginError('请输入用户名和密码。');
      return;
    }
    const submit = byId('login-submit');
    submit.disabled = true;
    submit.setAttribute('aria-busy', 'true');
    loginError('');
    try {
      const result = await postJSON('/api/auth/login', { username, password }, { skipAuthRedirect: true });
      byId('login-password').value = '';
      state.authRequired = true;
      signedIn(result.user);
    } catch (error) {
      loginError(errorMessage(error));
      byId('login-password').select();
    } finally {
      submit.disabled = false;
      submit.removeAttribute('aria-busy');
    }
  }

  async function logout() {
    try {
      await api('/api/auth/logout', { method: 'POST', skipAuthRedirect: true });
    } catch (error) {
      toast(errorMessage(error), true);
      return;
    }
    forgetVisitorKey();
    forgetEmbeddingKey();
    window.location.reload();
  }

  async function boot() {
    byId('login-form').addEventListener('submit', submitLogin);
    byId('logout-button').addEventListener('click', logout);
    try {
      const result = await api('/api/auth/me', { skipAuthRedirect: true });
      state.authRequired = result.auth_required !== false;
      signedIn(result.user);
    } catch (error) {
      showLogin(error.status === 401 ? '' : errorMessage(error));
    }
  }

  function showView(view, { updateHash = true, focus = true } = {}) {
    if (!Object.hasOwn(viewLabels, view)) view = 'workspace';
    state.view = view;
    Object.keys(viewLabels).forEach(name => { byId(`view-${name}`).hidden = name !== view; });
    $$('.nav-item').forEach(item => {
      const active = item.dataset.view === view;
      item.classList.toggle('is-active', active);
      if (active) item.setAttribute('aria-current', 'page');
      else item.removeAttribute('aria-current');
    });
    assign('page-title', viewLabels[view]);
    document.title = `${viewLabels[view]} · 知屿`;
    if (updateHash && window.location.hash !== `#${view}`) window.history.pushState(null, '', `#${view}`);
    if (view === 'library') renderLibrary();
    fitChatCard();
    if (focus) {
      byId('page-title').focus({ preventScroll: true });
      window.scrollTo({ top: 0, behavior: reducedMotion.matches ? 'instant' : 'smooth' });
    }
  }

  async function loadStatus({ feedback = false } = {}) {
    const request = ++state.statusRequest;
    state.statusLoading = true;
    byId('refresh-status').disabled = true;
    byId('refresh-status').setAttribute('aria-busy', 'true');
    updateComposer();
    try {
      const result = await api('/api/status');
      if (!result || typeof result.model_configured !== 'boolean' || !Array.isArray(result.retrieval_modes)) throw new Error('配置状态格式不完整，请确认服务版本后重试。');
      if (request !== state.statusRequest) return;
      if (result.browser_model?.enabled === true && !state.browser.support) {
        // Needed before choosing a default: the browser model is only preferred where it can run.
        state.browser.support = await probeWebGPU();
        if (request !== state.statusRequest) return;
      }
      state.status = result;
      state.statusError = '';
      if (!visitorProviders().some(item => item.name === state.visitor.provider)) {
        // Feature turned off, or the saved key belongs to a provider no longer offered:
        // do not keep a secret nobody can manage, and never send it to another provider.
        forgetVisitorKey();
        state.visitor = { provider: visitorProviders()[0]?.name || 'openai', apiKey: '', model: '', remember: false };
      }
      chooseAnswerModel();
      chooseEmbeddingModel();
      if (!state.defaultModeChosen) {
        if (!state.modeTouched) state.mode = result.model_configured ? 'agent' : 'search';
        state.defaultModeChosen = true;
      }
      const modes = availableRetrievals();
      if (!state.retrievalTouched || !modes.includes(state.retrieval)) {
        state.retrieval = modes.includes(result.default_retrieval) ? result.default_retrieval : modes[0];
      }
      currentTools().forEach(tool => {
        if (!state.knownTools.has(tool.name)) {
          state.enabledTools.add(tool.name);
          state.knownTools.add(tool.name);
        }
        if (tool.required || tool.name === requiredTool.name) state.enabledTools.add(tool.name);
      });
      if (feedback) toast('配置状态已刷新。这里只确认配置是否存在，未验证模型连接或额度。');
      return result;
    } catch (error) {
      if (request !== state.statusRequest) return;
      state.statusError = errorMessage(error);
      if (feedback) toast(state.statusError, true);
      return null;
    } finally {
      if (request === state.statusRequest) {
        state.statusLoading = false;
        byId('refresh-status').disabled = false;
        byId('refresh-status').removeAttribute('aria-busy');
        renderStatus();
        renderAnswerModel();
        renderRetrieval();
        renderTools();
        renderMode();
        renderStats();
        updateComposer();
      }
    }
  }

  function renderStatus() {
    const status = state.status;
    const chatProvider = currentChatProvider();
    const modelStatus = byId('model-status');
    const notice = byId('status-notice');
    const session = sessionAnswerModel();
    modelStatus.classList.toggle('is-error', Boolean(state.statusError));
    notice.classList.toggle('is-error', Boolean(state.statusError));
    if (state.statusError) {
      assign('model-status-title', '配置状态读取失败');
      assign('model-status-detail', '服务配置未知 · 未验证模型连接');
      notice.hidden = false;
      assign('status-notice-text', state.statusError);
      byId('status-notice-action').replaceChildren(document.createTextNode('重新读取'), icon('refresh'));
    } else if (status) {
      // The row says what answers this session. The banner is kept for what needs
      // attention: a start-up problem, or (for administrators) nothing being able to answer.
      const serverModel = `${chatProvider.label} ${text(status.model) || chatProvider.defaultModel}`;
      assign('model-status-title', session?.kind === 'server' ? `服务器模型 · ${serverModel}` : session ? session.title : '没有可用的回答模型');
      assign('model-status-detail', session?.kind === 'server' ? '已配置 · 未验证连接或额度' : session ? session.detail : '本地检索可用');
      const unanswered = !session && isAdmin() ? `服务器尚未配置回答模型（${chatProvider.keyEnv}），Agent 与 RAG 暂时不可用。` : '';
      const message = `${unanswered}${text(status.startup_notice)}`;
      notice.hidden = !message;
      assign('status-notice-text', message);
      byId('status-notice-action').replaceChildren(document.createTextNode('查看设置'), icon('arrow'));
    }
    const configured = status?.model_configured;
    // True when something other than the server's own model answers this session.
    const ownModel = !state.statusError && Boolean(session) && session.kind !== 'server';
    assign('settings-session-model', !status ? '尚未读取' : session ? session.name : '无 · 仅本地检索可用');
    assign('settings-server-model', state.statusError ? '本次读取失败，当前状态未知' : !status ? '尚未读取'
      : configured ? `${chatProvider.label} · ${text(status.model) || chatProvider.defaultModel} · 已配置，未验证连接或额度` : '此实例未配置');
    assign('settings-model-badge', state.statusError ? '读取失败' : ownModel ? session.badge : session ? '服务器模型 · 未验证' : status ? '尚未配置' : '状态未知');
    assign('settings-provider', status ? `${chatProvider.label}${state.statusError ? ' · 上次读取' : ''}` : '尚未读取');
    assign('settings-model-description', !status ? 'Agent 与 RAG 使用的回答模型'
      : ownModel ? session.description
        : session ? `本次会话的 Agent 与 RAG 使用服务器配置的 ${chatProvider.label} 模型`
          : '此实例没有可用的回答模型，Agent 与 RAG 暂时不可用');
    assign('settings-model', text(status?.model, '—'));
    assign('settings-key', state.statusError ? '本次读取失败，当前状态未知' : configured ? `${chatProvider.keyEnv} 已配置 · 密钥仅在服务器` : status ? `尚未配置 ${chatProvider.keyEnv}` : '状态未知');
    assign('settings-visitor-keys', !status ? '尚未读取' : visitorProviders().length
      ? `已开启 · ${visitorProviders().map(item => item.label).join(' / ')} · 密钥不保存在服务器`
      : '此实例未开启');
    assign('settings-browser-model', !status ? '尚未读取' : !browserModel() ? '此实例未开启'
      : `已开启 · ${text(browserModel().label)} · ${state.browser.support?.ok ? '此浏览器支持 WebGPU' : '此浏览器没有可用的 WebGPU'}`);
    assign('model-env-example', status ? modelConfigExample(chatProvider) : '# 尚未读取当前服务商。请刷新配置状态，或查看下方切换说明。');
    assign('model-env-help', status
      ? `${state.statusError ? '当前读取失败，以下依据上次取得的服务商。' : ''}这是 ${chatProvider.label} 的公开默认配置示例，不是实际密钥或完整配置。.env 中可使用你有权访问的模型。${chatProvider.name === 'openai' ? 'Agent 工具由服务器通过 Responses API 调用。' : ''}`
      : '配置示例不包含实际密钥。请勿把密钥粘贴到问题或文档中。');
    assign('settings-status-notice', state.statusError || text(status?.notice) || '本页只读取配置是否存在，不测试模型连接、不查询余额，也不读取实际密钥。');
    const provider = text(status?.embedding_provider, 'unknown');
    const serverModel = text(status?.embedding_models?.server?.model);
    assign('settings-embedding', provider === 'none' ? '未配置 · 关键词检索可用' : provider === 'openai' ? `OpenAI 兼容服务${serverModel ? ` · ${serverModel}` : ''} · 已配置` : provider === 'ollama' ? `Ollama${serverModel ? ` · ${serverModel}` : ''} · 已配置` : '尚未读取');
    // The row above is the server's own configuration; this one is what the session uses.
    assign('settings-session-embedding', status ? sessionEmbedding().name : '尚未读取');
    assign('settings-visitor-embeddings', !status ? '尚未读取' : embeddingProviders().length
      ? `已开启 · ${embeddingProviders().map(item => `${item.label} ${item.models.join(' / ')}`).join('；')} · 密钥不保存在服务器`
      : '此实例未开启');
    assign('settings-retrieval', status ? availableRetrievals().map(mode => retrievalLabels[mode]).join(' / ') : '尚未读取');
    const version = status?.version ? `知屿 v${text(status.version)}` : '知屿';
    assign('settings-version', version);
    assign('sidebar-version', version);
    const maxMB = nonnegative(status?.limits?.upload_mb, 10) || 10;
    $$('[data-upload-limit]').forEach(element => { element.textContent = String(maxMB); });
    renderEmbeddingModel();
    fitChatCard();
  }

  // The chat card fills the rest of the first screen, so the composer is visible without
  // scrolling whatever sits above the card (status row, banner). CSS has a fallback.
  function fitChatCard() {
    const card = byId('chat-card');
    if (state.view !== 'workspace' || !card.getClientRects().length) return;
    card.style.setProperty('--chat-top', `${Math.round(card.getBoundingClientRect().top + window.scrollY)}px`);
  }

  function renderRetrieval() {
    const select = byId('retrieval');
    select.replaceChildren();
    availableRetrievals().forEach(mode => {
      const option = node('option', '', retrievalLabels[mode]);
      option.value = mode;
      select.append(option);
    });
    select.value = state.retrieval;
    updateComposerSummary();
    const maximum = Math.max(1, Math.min(8, Math.floor(nonnegative(state.status?.limits?.top_k, 8) || 8)));
    byId('top-k').max = String(maximum);
    if (Number(byId('top-k').value) > maximum) byId('top-k').value = String(maximum);
    assign('top-k-output', byId('top-k').value);
    updateRetrievalDescription();
  }

  // What the next question will be run with, next to the send button. Read-only: the
  // controls themselves live in the configuration panel, which this opens.
  function updateComposerSummary() {
    const scope = state.scope === 'selected' ? `已选 ${state.selectedDocuments.size} 篇文档` : '全部文档';
    assign('composer-summary-label', `${retrievalLabels[state.retrieval]} · ${scope}`);
    // Its own element, so a narrow screen shortens the label and never hides the filter.
    byId('composer-summary-filter').hidden = !state.filter.size;
    assign('composer-summary-filter', state.filter.size ? `筛选 ${chosenValues()} 项` : '');
    // The visible text stays the start of the accessible name; the rest is for screen readers.
    assign('composer-summary-more', `返回 ${byId('top-k').value} 个片段。打开工作台配置`);
  }
  // ---- One-column layouts: the configuration panel opens from the top of the workbench ----
  // Below the conversation it would be a long scroll away from a first-time visitor who has
  // to choose a model or enter a key. So in a one-column layout the panel moves under the
  // status row (in the document too, which keeps the focus order right) and stays closed
  // until asked for; on wide screens it is the right-hand column and always open.
  const compactLayout = window.matchMedia('(max-width: 920px)');
  function placeConfig() {
    const card = byId('workspace-config');
    const compact = compactLayout.matches;
    const home = compact ? byId('config-slot') : $('.workspace-aside');
    if (card.parentElement !== home) home.prepend(card);
    card.classList.toggle('is-collapsed', compact && !state.configOpen);
    byId('config-toggle').setAttribute('aria-expanded', String(state.configOpen));
    assign('config-toggle-label', state.configOpen ? '收起' : '更改');
    fitChatCard();
  }
  function setConfigOpen(open) {
    state.configOpen = open;
    placeConfig();
  }
  // Brings a control of the configuration panel into view and focuses it.
  function revealConfig(control) {
    if (compactLayout.matches && !state.configOpen) setConfigOpen(true);
    control.scrollIntoView({ block: 'center', behavior: reducedMotion.matches ? 'instant' : 'smooth' });
    control.focus({ preventScroll: true });
  }
  function setRetrieval(mode) {
    if (!Object.hasOwn(retrievalLabels, mode) || state.inFlight) return;
    state.retrieval = mode;
    state.retrievalTouched = true;
    const select = byId('retrieval');
    if (select.value !== mode) select.value = mode;
    updateComposerSummary();
    updateRetrievalDescription();
    renderStatus();
    renderMode();
  }
  const retrievalDescriptions = {
    bm25: '按词语匹配查找片段，不需要向量模型。',
    vector: '按语义查找片段；首次生成向量可能较慢。',
    hybrid: '合并关键词检索与向量检索的结果。',
  };
  function updateRetrievalDescription() {
    const embedding = sessionEmbedding();
    const own = embedding.kind === 'visitor' && state.retrieval !== 'bm25';
    assign('retrieval-description', own
      ? `${state.retrieval === 'hybrid' ? '合并关键词检索与向量检索的结果' : '按语义查找片段'}。向量由 ${embedding.source} 生成，首次较慢。`
      : retrievalDescriptions[state.retrieval]);
  }

  // The in-browser model only does fixed RAG; it cannot drive the Agent tool loop.
  function modeAvailable(mode) { return !(mode === 'agent' && state.answerModel === 'browser'); }
  function setMode(mode, manual = true) {
    if (!Object.hasOwn(labels, mode) || state.inFlight || !modeAvailable(mode)) return;
    state.mode = mode;
    if (manual) state.modeTouched = true;
    hideComposerError();
    renderMode();
    renderTools();
    updateComposer();
  }

  function renderMode() {
    $$('[data-mode]').forEach(tab => {
      const active = tab.dataset.mode === state.mode;
      tab.classList.toggle('is-active', active);
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
      tab.disabled = Boolean(state.inFlight) || !modeAvailable(tab.dataset.mode);
      tab.classList.toggle('is-unavailable', !modeAvailable(tab.dataset.mode));
      tab.title = modeAvailable(tab.dataset.mode) ? '' : '浏览器模型只支持 RAG';
    });
    byId('chat-panel').setAttribute('aria-labelledby', `mode-${state.mode}`);
    const vector = state.retrieval !== 'bm25';
    const descriptions = {
      agent: '模型按需调用工具检索文档，给出带来源引用的回答。',
      rag: state.answerModel === 'browser' ? '服务器先检索相关片段，再由你浏览器里的模型根据片段生成回答。' : '先检索相关片段，再由模型根据片段生成回答。',
      search: !vector ? '直接检索文档原文，不调用语言模型。'
        : sessionEmbedding().kind === 'visitor' ? `检索文档原文，不调用语言模型；向量由 ${sessionEmbedding().source} 生成。`
          : '检索文档原文，不调用语言模型；使用服务器向量模型。',
    };
    assign('mode-description', descriptions[state.mode]);
    const captions = { server: '服务器模型', browser: '浏览器模型', visitor: '我的 API Key' };
    assign('mode-caption', state.mode === 'search' ? (!vector ? '不需要 API Key' : sessionEmbedding().kind === 'visitor' ? '向量模型用我的 API Key' : '服务器向量模型') : captions[state.answerModel] || '需要回答模型');
    const warning = byId('mode-warning');
    const problem = state.mode !== 'search' && state.status ? answerModelProblem() : '';
    warning.hidden = !problem;
    if (problem) warning.textContent = `${labels[state.mode]} 需要回答模型：${problem}现在不会发起模型调用；可切换「本地检索」先查看原文。`;
    byId('tool-group').hidden = state.mode !== 'agent';
  }

  function renderTools() {
    const container = byId('tool-controls');
    container.replaceChildren();
    const tools = currentTools();
    tools.forEach((tool, index) => {
      const required = Boolean(tool.required) || tool.name === requiredTool.name;
      const row = node('label', 'tool-row');
      row.title = text(tool.description);
      const glyph = node('span', 'tool-glyph');
      glyph.append(icon(({ search_knowledge: 'search', read_chunk: 'book', list_documents: 'library' })[tool.name] || 'sliders'));
      const content = node('span', 'tool-label');
      content.append(node('strong', '', text(tool.label) || tool.name), node('small', '', text(tool.description)));
      const input = node('input', 'tool-switch');
      input.type = 'checkbox';
      input.id = `tool-toggle-${index}`;
      input.checked = required || state.enabledTools.has(tool.name);
      input.disabled = required || state.mode !== 'agent' || Boolean(state.inFlight) || !state.status;
      input.setAttribute('aria-label', `${text(tool.label) || tool.name}${required ? '，必需工具' : ''}`);
      input.addEventListener('change', () => {
        if (input.checked) state.enabledTools.add(tool.name);
        else state.enabledTools.delete(tool.name);
      });
      row.append(glyph, content);
      if (required) row.append(node('span', 'tool-required', '必需'));
      row.append(input);
      container.append(row);
    });
  }

  async function loadDocuments({ feedback = false } = {}) {
    const request = ++state.documentsRequest;
    state.documentsLoading = true;
    byId('refresh-library').disabled = true;
    byId('library-surface').setAttribute('aria-busy', 'true');
    if (!state.documentsLoaded) renderLibrary();
    try {
      const result = await api('/api/documents');
      if (!result || !Array.isArray(result.documents)) throw new Error('文档列表格式不完整，请稍后重试。');
      if (request !== state.documentsRequest) return;
      state.documents = result.documents.filter(doc => doc && typeof doc.id === 'string');
      state.documentsLoaded = true;
      state.documentsError = '';
      const existing = new Set(state.documents.map(doc => doc.id));
      state.selectedDocuments.forEach(id => { if (!existing.has(id)) state.selectedDocuments.delete(id); });
      if (feedback) toast(`文档列表已刷新，共 ${state.documents.length} 篇文档。`);
      return result;
    } catch (error) {
      if (request !== state.documentsRequest) return;
      state.documentsError = errorMessage(error);
      if (feedback) toast(state.documentsError, true);
      return null;
    } finally {
      if (request === state.documentsRequest) {
        state.documentsLoading = false;
        byId('refresh-library').disabled = false;
        byId('library-surface').removeAttribute('aria-busy');
        renderLibrary();
        renderStats();
        renderScope();
        updateComposer();
        // The filterable metadata changes with the library, so it is re-read with it.
        if (!state.documentsError) loadFacets();
      }
    }
  }

  function renderStats() {
    const documents = state.documentsLoaded ? state.documents.length : state.status?.documents;
    const chunks = state.documentsLoaded ? state.documents.reduce((sum, doc) => sum + nonnegative(doc.chunks), 0) : state.status?.chunks;
    $$('[data-document-count]').forEach(element => { element.textContent = documents === undefined ? '—' : pluralCount(documents); });
    $$('[data-chunk-count]').forEach(element => { element.textContent = chunks === undefined ? '—' : pluralCount(chunks); });
    byId('empty-library-callout').hidden = !state.documentsLoaded || state.documents.length > 0;
    const preview = byId('knowledge-preview');
    preview.replaceChildren();
    if (state.documentsError) {
      preview.append(node('p', '', '暂时无法读取文档列表。'), button('重新读取', 'text-button', () => loadDocuments({ feedback: true }), 'refresh'));
    } else if (!state.documentsLoaded) {
      preview.append(node('p', '', '正在读取文档列表…'));
    } else if (!state.documents.length) {
      preview.append(node('p', '', isAdmin() ? '还没有文档。可以导入文件，或载入示例文档。' : '还没有文档，需要管理员导入。'));
    } else {
      state.documents.slice(0, 3).forEach(doc => {
        const item = button(documentTitle(doc), 'preview-document', () => openPreview(doc.id), 'file');
        item.title = documentTitle(doc);
        preview.append(item);
      });
      if (state.documents.length > 3) preview.append(node('p', '', `另有 ${state.documents.length - 3} 篇文档`));
    }
  }

  function renderScope() {
    const selected = state.scope === 'selected';
    $$('input[name="scope-mode"]').forEach(input => {
      input.checked = input.value === state.scope;
      input.disabled = Boolean(state.inFlight);
    });
    const container = byId('scope-list');
    container.replaceChildren();
    container.hidden = !selected;
    if (selected) {
      if (!state.documentsLoaded) container.append(node('p', 'scope-empty', '尚未读取到文档列表，请稍后重试。'));
      else if (!state.documents.length) container.append(node('p', 'scope-empty', '知识库里还没有文档。'));
      state.documents.forEach(doc => {
        const row = node('label', 'scope-document');
        const input = node('input');
        input.type = 'checkbox';
        input.checked = state.selectedDocuments.has(doc.id);
        input.disabled = Boolean(state.inFlight);
        input.addEventListener('change', () => {
          if (input.checked) state.selectedDocuments.add(doc.id);
          else state.selectedDocuments.delete(doc.id);
          updateScopeSummary();
          hideComposerError();
        });
        row.append(input, node('span', '', documentTitle(doc)));
        container.append(row);
      });
    }
    updateScopeSummary();
  }

  function updateScopeSummary() {
    const selected = state.scope === 'selected';
    const label = selected ? `已选 ${state.selectedDocuments.size} 篇` : '全部文档';
    assign('scope-summary', `${label}${filterLabel()}`);
    updateComposerSummary();
    const filtered = state.filter.size > 0;
    assign('scope-help', selected
      ? !state.selectedDocuments.size ? '请至少勾选一篇文档；不会自动扩大到全部文档。'
        : filtered ? '只在勾选的文档中检索，并且只检索符合下方筛选的文档。' : '只在勾选的文档中检索。'
      : filtered ? '在知识库的所有文档中，只检索符合下方筛选的文档。' : '检索知识库中的所有文档。');
    updateFilterStatus();
  }

  // ---- Metadata filter: narrows the scope further; the server applies it ----
  // The same limits as the server (app/facets.py), which rejects anything beyond them.
  const filterLimits = { keys: 8, values: 20, queryBytes: 6000 };
  // Close to the server's folding (NFKC, case, whitespace). Only used to recognise a
  // chosen value in a refreshed list; matching documents is always the server's job.
  function foldLabel(value) { return value.normalize('NFKC').toLowerCase().split(/\s+/).filter(Boolean).join(' '); }
  function chosenValues() {
    let count = 0;
    state.filter.forEach(entry => { count += entry.values.size; });
    return count;
  }
  function filterLabel() { return state.filter.size ? ` · 筛选 ${chosenValues()} 项` : ''; }
  // The request field: { key: [value, …] }, or null when nothing is chosen.
  function currentFilter() {
    if (!state.filter.size) return null;
    return Object.fromEntries(Array.from(state.filter.values(), entry => [entry.key, Array.from(entry.values.values())]));
  }
  function describeFilter(filter) {
    const described = Object.entries(filter).map(([key, values]) => `${key}＝${Array.isArray(values) ? values.join(' 或 ') : ''}`).join('；');
    return described.length > 120 ? `${described.slice(0, 120)}…` : described;
  }

  async function loadFacets() {
    const request = ++state.facetsRequest;
    try {
      const result = await api('/api/facets');
      if (request !== state.facetsRequest) return;
      if (!result || !Array.isArray(result.facets)) throw new Error('筛选项格式不完整。');
      state.facets = result.facets.filter(facet => facet && typeof facet.key === 'string' && Array.isArray(facet.values)).map(facet => {
        const values = facet.values.filter(item => item && typeof item.value === 'string');
        return { key: facet.key, values, total: Math.max(values.length, Math.floor(nonnegative(facet.total_values))) };
      });
      state.facetTotals = { keys: Math.floor(nonnegative(result.total_keys)), documents: Math.floor(nonnegative(result.documents)), without: Math.floor(nonnegative(result.without_metadata)) };
    } catch {
      if (request !== state.facetsRequest) return;
      // The previous list stays. What was chosen is kept either way and still sent.
    }
    renderFilter();
    refreshFilterMatch();
  }

  // One closed <details> per key. A chosen value the server no longer lists is still
  // shown, ticked: dropping it here would silently widen the next search.
  function renderFilter() {
    const container = byId('scope-filter-groups');
    const opened = new Set($$('details[open]', container).map(element => element.dataset.key));
    const groups = new Map();
    state.facets.forEach(facet => groups.set(foldLabel(facet.key), { key: facet.key, total: facet.total, rows: facet.values.map(item => ({ value: item.value, count: Math.floor(nonnegative(item.count)) })) }));
    const keysCut = state.facetTotals.keys > state.facets.length;
    state.filter.forEach((entry, foldedKey) => {
      let group = groups.get(foldedKey);
      if (group) entry.key = group.key;
      else groups.set(foldedKey, group = { key: entry.key, total: 0, rows: [], missing: keysCut ? 'unlisted' : 'gone' });
      const cut = group.total > group.rows.length;
      entry.values.forEach((value, folded) => {
        const listed = group.rows.find(row => foldLabel(row.value) === folded);
        if (listed) entry.values.set(folded, listed.value);
        else group.rows.push({ value, count: 0, missing: group.missing || (cut ? 'unlisted' : 'gone') });
      });
    });
    container.replaceChildren();
    groups.forEach((group, foldedKey) => {
      const details = node('details', 'hint-details facet-group');
      details.dataset.key = foldedKey;
      details.open = opened.has(foldedKey) || state.filter.has(foldedKey);
      const summary = node('summary');
      summary.append(node('span', 'facet-key', group.key), node('span', 'facet-summary'));
      const values = node('div', 'facet-values');
      group.rows.forEach(row => {
        const label = node('label', `scope-document facet-value${row.missing ? ' is-missing' : ''}`);
        const input = node('input');
        input.type = 'checkbox';
        input.checked = Boolean(state.filter.get(foldedKey)?.values.has(foldLabel(row.value)));
        input.disabled = Boolean(state.inFlight);
        input.addEventListener('change', () => toggleFilterValue(foldedKey, group.key, row.value, input));
        const count = row.missing === 'gone' ? '0 篇 · 已不在知识库' : row.missing ? '未列出 · 仍会用于筛选' : `${pluralCount(row.count)} 篇`;
        label.append(input, node('span', 'facet-value-text', row.value), node('span', 'facet-count', count));
        values.append(label);
      });
      const listed = group.rows.filter(row => !row.missing).length;
      if (group.total > listed) values.append(node('p', 'scope-empty', `只列出最常见的 ${listed} 个取值（共 ${group.total} 个）。`));
      details.append(summary, values);
      container.append(details);
    });
    if (keysCut) container.append(node('p', 'scope-empty', `只列出 ${state.facets.length} 个字段（共 ${state.facetTotals.keys} 个）。`));
    byId('scope-filter').hidden = !groups.size;
    updateFilterSummary();
  }

  // The parts that change with every tick, updated in place so focus stays on the box.
  function updateFilterSummary() {
    $$('#scope-filter-groups > details').forEach(details => {
      const chosen = state.filter.get(details.dataset.key)?.values.size || 0;
      const facet = state.facets.find(item => foldLabel(item.key) === details.dataset.key);
      const total = facet ? `${pluralCount(facet.total)} 个取值` : state.facetTotals.keys > state.facets.length ? '未列出' : '已不在知识库';
      $('.facet-summary', details).textContent = chosen ? `已选 ${chosen} · ${total}` : total;
    });
    byId('scope-filter-clear').hidden = !state.filter.size;
    updateScopeSummary();
  }

  function toggleFilterValue(foldedKey, key, value, input) {
    const entry = state.filter.get(foldedKey);
    if (input.checked) {
      const full = entry ? entry.values.size >= filterLimits.values : state.filter.size >= filterLimits.keys;
      if (full) {
        input.checked = false;
        const message = entry ? `每个字段最多选择 ${filterLimits.values} 个取值。` : `最多同时按 ${filterLimits.keys} 个字段筛选。`;
        assign('scope-filter-status', message);
        announce(message);
        return;
      }
      if (entry) entry.values.set(foldLabel(value), value);
      else state.filter.set(foldedKey, { key, values: new Map([[foldLabel(value), value]]) });
    } else if (entry) {
      entry.values.delete(foldLabel(value));
      if (!entry.values.size) state.filter.delete(foldedKey);
    }
    hideComposerError();
    updateFilterSummary();
    refreshFilterMatch();
  }

  function clearFilter() {
    if (state.inFlight) return;
    state.filter.clear();
    hideComposerError();
    renderFilter();
    refreshFilterMatch();
    byId('scope-details').firstElementChild.focus();
  }

  // Asks the server which documents the filter matches (GET carries it in the URL, so a
  // very long filter has no preview; the question itself always sends it in the body).
  async function refreshFilterMatch() {
    const request = ++state.filterRequest;
    const filter = currentFilter();
    state.filterMatch = null;
    state.filterNote = '';
    if (filter) {
      const query = `metadata_filter=${encodeURIComponent(JSON.stringify(filter))}`;
      if (query.length > filterLimits.queryBytes) state.filterNote = '筛选条件较多，无法预览匹配数量';
      else {
        state.filterNote = '正在核对匹配的文档…';
        updateFilterStatus();
        try {
          const result = await api(`/api/documents?${query}`);
          if (request !== state.filterRequest) return;
          if (!result || !Array.isArray(result.documents)) throw new Error('匹配结果格式不完整。');
          state.filterMatch = new Set(result.documents.map(doc => doc?.id).filter(id => typeof id === 'string'));
          state.filterNote = '';
        } catch {
          if (request !== state.filterRequest) return;
          state.filterNote = '暂时无法预览匹配数量';
        }
      }
    }
    updateFilterStatus();
  }

  // Documents the next question can read, as far as the server has confirmed; null = unknown.
  function filteredScopeSize() {
    if (!state.filter.size || !state.filterMatch) return null;
    if (state.scope !== 'selected') return state.filterMatch.size;
    return Array.from(state.selectedDocuments).filter(id => state.filterMatch.has(id)).length;
  }

  function updateFilterStatus() {
    const without = state.facetTotals.without;
    const unreachable = without ? `${pluralCount(without)} 篇文档没有可筛选的元数据` : '';
    let message = unreachable ? `${unreachable}，启用筛选后不会被检索。` : '';
    if (state.filter.size) {
      const size = filteredScopeSize();
      if (size === null) message = state.filterNote.endsWith('…') ? state.filterNote : `${state.filterNote || '尚未核对匹配数量'}；发送时服务器仍会应用筛选。`;
      else if (!size) message = '当前检索范围内没有文档符合筛选条件；发送时不会自动扩大到全部文档。';
      else message = state.scope === 'selected' ? `勾选的文档中有 ${pluralCount(size)} 篇符合筛选条件。` : `有 ${pluralCount(size)} 篇文档符合筛选条件。`;
      if (unreachable && size !== null) message += `另有 ${unreachable}，筛选后不会被检索。`;
    }
    const status = byId('scope-filter-status');
    status.textContent = message;
    status.classList.toggle('is-empty-scope', Boolean(state.filter.size) && filteredScopeSize() === 0);
  }

  // Front matter as text for the document preview. Keys starting with "_" are internal.
  function metadataEntries(metadata) {
    if (!metadata || typeof metadata !== 'object' || Array.isArray(metadata)) return [];
    const clip = (value, limit) => value.length > limit ? `${value.slice(0, limit)}…` : value;
    const show = value => value === null || value === undefined || value === '' ? '—'
      : typeof value === 'object' ? JSON.stringify(value) : String(value);
    return Object.entries(metadata).filter(([key]) => !key.trim().startsWith('_')).slice(0, 40).map(([key, value]) => [
      clip(key, 80),
      clip(Array.isArray(value) && value.every(item => item === null || typeof item !== 'object') ? value.map(show).join('、') || '—' : show(value), 300),
    ]);
  }

  function renderLibrary() {
    const surface = byId('library-surface');
    surface.replaceChildren();
    assign('library-count', state.documentsLoaded ? state.documents.length : '—');
    assign('library-filter-summary', '');
    if (!state.documentsLoaded && state.documentsLoading) {
      const empty = node('div', 'empty-state');
      empty.append(node('span', 'spinner'), node('h3', '', '正在读取文档列表'), node('p', '', '正在从服务器获取最新内容。'));
      surface.append(empty);
      return;
    }
    if (state.documentsError && !state.documentsLoaded) {
      const empty = node('div', 'empty-state');
      empty.append(icon('warning'), node('h3', '', '无法读取文档列表'), node('p', '', state.documentsError), button('重新读取', 'button button-secondary', () => loadDocuments({ feedback: true }), 'refresh'));
      surface.append(empty);
      return;
    }
    if (state.documentsError) {
      const warning = node('div', 'notice is-error');
      warning.append(icon('warning'), node('p', '', `刷新失败，下方保留上次读取的列表。${state.documentsError}`));
      surface.append(warning);
    }
    if (!state.documents.length) {
      const empty = node('div', 'empty-state');
      if (isAdmin()) empty.append(icon('library'), node('h3', '', '还没有文档'), node('p', '', '在上方导入文件，或先载入示例文档。'), button('载入示例文档', 'button button-secondary', seedDocuments, 'sparkles'));
      else empty.append(icon('library'), node('h3', '', '还没有文档'), node('p', '', '管理员导入后，文档会显示在这里。'));
      surface.append(empty);
      return;
    }
    const query = byId('library-filter').value.trim().toLocaleLowerCase('zh-CN');
    const type = byId('library-type').value;
    const filtered = state.documents.filter(doc =>
      (!query || `${documentTitle(doc)} ${text(doc.name)}`.toLocaleLowerCase('zh-CN').includes(query)) &&
      (type === 'all' || documentType(doc) === type)
    );
    assign('library-filter-summary', `显示 ${filtered.length} / ${state.documents.length} 篇`);
    if (!filtered.length) {
      const empty = node('div', 'empty-state');
      empty.append(icon('search'), node('h3', '', '没有找到匹配的文档'), node('p', '', '试试其他关键词，或更改文件格式筛选。'), button('清除筛选', 'button button-secondary', () => {
        byId('library-filter').value = '';
        byId('library-type').value = 'all';
        renderLibrary();
        byId('library-filter').focus();
      }));
      surface.append(empty);
      return;
    }
    const table = node('table', 'library-table');
    const caption = node('caption', 'sr-only', '文档列表，导入时间按浏览器所在时区显示');
    const colgroup = node('colgroup');
    for (let index = 0; index < 4; index++) colgroup.append(node('col'));
    const head = node('thead');
    const headRow = node('tr');
    ['文档名称', '片段 / 大小', '导入日期', '操作'].forEach(label => {
      const cell = node('th', '', label);
      cell.scope = 'col';
      headRow.append(cell);
    });
    head.append(headRow);
    const body = node('tbody');
    filtered.forEach(doc => {
      const row = node('tr');
      const nameCell = node('td');
      const documentCell = node('div', 'document-cell');
      const typeIcon = node('span', `document-type-icon type-${['md', 'txt', 'pdf'].includes(documentType(doc)) ? documentType(doc) : 'md'}`);
      typeIcon.setAttribute('aria-hidden', 'true');
      typeIcon.append(icon('file'), node('span', '', documentType(doc).toUpperCase() || 'DOC'));
      const nameWrap = node('div', 'document-name-wrap');
      const title = button(documentTitle(doc), 'document-title', () => openPreview(doc.id));
      title.title = `预览：${documentTitle(doc)}`;
      const name = node('span', 'document-name');
      if (doc.is_sample) name.append(node('span', 'sample-label', '示例'));
      name.append(document.createTextNode(text(doc.name)));
      name.title = text(doc.name);
      nameWrap.append(title, name);
      documentCell.append(typeIcon, nameWrap);
      nameCell.append(documentCell);
      const countCell = node('td');
      countCell.append(node('span', 'cell-primary', `${pluralCount(doc.chunks)} 片段`), node('span', 'cell-secondary', formatBytes(doc.size)));
      const dateCell = node('td');
      dateCell.append(node('span', 'cell-primary', formatDate(doc.created_at)), node('span', 'cell-secondary', formatTime(doc.created_at)));
      dateCell.title = formatDate(doc.created_at, true);
      const actionsCell = node('td');
      const actions = node('div', 'document-actions');
      actions.append(iconButton(`预览 ${documentTitle(doc)}`, 'eye', () => openPreview(doc.id)));
      // Members cannot delete; the server enforces this too, the button is only hidden for clarity.
      if (isAdmin()) actions.append(iconButton(`删除 ${documentTitle(doc)}`, 'trash', () => confirmDelete(doc), 'delete-document'));
      actionsCell.append(actions);
      row.append(nameCell, countCell, dateCell, actionsCell);
      body.append(row);
    });
    table.append(caption, colgroup, head, body);
    surface.append(table);
  }

  function hideComposerError() {
    byId('composer-error').hidden = true;
    assign('composer-error', '');
  }
  function composerError(message) {
    assign('composer-error', message);
    byId('composer-error').hidden = false;
    announce(message);
  }
  function updateComposer() {
    const busy = Boolean(state.inFlight);
    byId('chat-form').setAttribute('aria-busy', String(busy));
    byId('question').disabled = busy;
    byId('send-button').disabled = busy || !byId('question').value.trim() || (!state.status && state.statusLoading);
    assign('send-label', busy ? '请求中' : state.mode === 'search' ? '开始检索' : '发送问题');
    byId('new-chat').disabled = busy || !state.turns.length;
    byId('retrieval').disabled = busy || !state.status;
    $$('#embedding-model, #embedding-api-key, #embedding-remember').forEach(element => { element.disabled = busy || !state.status; });
    byId('top-k').disabled = busy;
    $$('[data-prompt]').forEach(element => { element.disabled = busy; });
    $$('[data-mode]').forEach(element => { element.disabled = busy || !modeAvailable(element.dataset.mode); });
    $$('input[name="scope-mode"], #scope-list input, #scope-filter-groups input, #scope-filter-clear').forEach(element => { element.disabled = busy; });
    byId('welcome').hidden = Boolean(state.turns.length);
  }
  function fillQuestion(question) {
    if (state.inFlight) return;
    byId('question').value = question;
    hideComposerError();
    updateComposer();
    byId('question').focus();
    resizeQuestion();
  }
  function resizeQuestion() {
    const input = byId('question');
    input.style.height = 'auto';
    input.style.height = `${Math.min(190, Math.max(62, input.scrollHeight))}px`;
  }

  function scrollToTurn(turn) {
    if (state.view !== 'workspace' || !turn.element?.isConnected) return;
    const scroller = byId('conversation-scroll');
    const relativeTop = turn.element.getBoundingClientRect().top - scroller.getBoundingClientRect().top + scroller.scrollTop;
    scroller.scrollTo({ top: Math.max(0, relativeTop - 12), behavior: reducedMotion.matches ? 'instant' : 'smooth' });
  }

  async function submitQuestion() {
    if (state.inFlight) return;
    const message = byId('question').value.trim();
    if (!message) { byId('question').focus(); return; }
    hideComposerError();
    if (message.length > 4000) {
      composerError('单次问题最多支持 4000 个字符，请缩短问题后再试。');
      return;
    }
    if (!state.status) {
      composerError(state.statusLoading ? '正在读取配置，请稍候再试。' : '尚未取得服务器配置。请点击上方「重新读取」，确认服务状态后再试。');
      return;
    }
    const useVisitorKey = state.mode !== 'search' && state.answerModel === 'visitor';
    if (state.mode !== 'search' && answerModelProblem()) {
      composerError(`${labels[state.mode]} 需要回答模型：${answerModelProblem()}没有发起模型请求。也可以切换「本地检索」。`);
      if (state.answerModel === 'visitor') {
        renderVisitorKeyError(true);
        revealConfig(byId('visitor-api-key'));
      }
      if (state.answerModel === 'browser' && !byId('browser-model-load').hidden) revealConfig(byId('browser-model-load'));
      return;
    }
    // The embedding key is needed, and sent, only when this question uses vectors.
    const embedding = state.retrieval !== 'bm25' ? embeddingChoice() : noEmbedding;
    if (embedding.kind === 'visitor' && embeddingKeyProblem()) {
      composerError(`${retrievalLabels[state.retrieval]}需要向量模型的 API Key：${embeddingKeyProblem()}没有发起请求。也可以把「检索方式」改回关键词检索。`);
      renderEmbeddingKeyError(true);
      revealConfig(byId('embedding-api-key'));
      return;
    }
    const useBrowserModel = state.mode === 'rag' && state.answerModel === 'browser';
    const questionLimit = Math.floor(nonnegative(browserModel()?.max_question_chars, 600)) || 600;
    if (useBrowserModel && message.length > questionLimit) {
      composerError(`浏览器模型的上下文很小，问题请控制在 ${questionLimit} 个字符以内。`);
      return;
    }
    if (state.documentsLoaded && !state.documents.length) {
      composerError(isAdmin() ? '知识库里还没有文档。请先导入文件，或载入示例文档。' : '知识库里还没有文档，需要管理员导入后才能提问。');
      return;
    }
    if (state.scope === 'selected' && !state.selectedDocuments.size) {
      composerError('已选择「指定文档」，请至少勾选一篇文档，或改回「全部文档」。');
      byId('scope-details').open = true;
      revealConfig(byId('scope-details').firstElementChild);
      return;
    }
    const filter = currentFilter();
    if (filter && filteredScopeSize() === 0) {
      // The server would answer the same; saying so here keeps the question in the box.
      composerError('当前检索范围内没有文档符合元数据筛选条件，没有发起请求。请调整筛选或检索范围；不会自动扩大到全部文档。');
      byId('scope-details').open = true;
      revealConfig(byId('scope-details').firstElementChild);
      return;
    }
    // Retain complete, recent user/assistant pairs within the server's history budget.
    const history = [];
    let historyLength = 0;
    for (const previous of state.turns.filter(turn => turn.response).reverse()) {
      const answer = text(previous.response.answer);
      const pairLength = previous.message.length + answer.length;
      if (!answer || answer.length > 16000 || history.length + 2 > 12 || historyLength + pairLength > 32000) break;
      history.unshift({ role: 'user', content: previous.message }, { role: 'assistant', content: answer });
      historyLength += pairLength;
    }
    const tools = currentTools().filter(tool => tool.required || tool.name === requiredTool.name || state.enabledTools.has(tool.name)).map(tool => tool.name);
    const payload = {
      message, mode: state.mode, retrieval: state.retrieval,
      top_k: Number(byId('top-k').value),
      document_ids: state.scope === 'selected' ? Array.from(state.selectedDocuments) : [],
      tools: Array.from(new Set([requiredTool.name, ...tools])), history,
    };
    // Omitted when nothing is chosen; with it the server narrows every search of the turn.
    if (filter) payload.metadata_filter = filter;
    // The key rides only in the request body below. It is never part of `payload`, which
    // the turn keeps for rendering and retries.
    const provider = useVisitorKey ? visitorProvider() : null;
    // With the browser model the server only retrieves ("retrieve"); the turn is still RAG.
    const body = useVisitorKey
      ? { ...payload, visitor_key: { provider: provider.name, api_key: state.visitor.apiKey, ...(state.visitor.model ? { model: state.visitor.model } : {}) } }
      : useBrowserModel ? { ...payload, mode: 'retrieve' } : payload;
    // Same rule for the embedding key: a copy of the body carries it, `payload` never does.
    const sent = embedding.kind === 'visitor'
      ? { ...body, visitor_embedding: { provider: embedding.provider.name, model: embedding.model, api_key: embeddingApiKey(embedding) } }
      : body;
    const turn = { id: state.nextTurnId++, message, request: payload, embeddingSource: sessionEmbedding().source, modelSource: useVisitorKey ? `我的 ${provider.label} API Key` : useBrowserModel ? '浏览器模型' : '', browserGenerated: useBrowserModel, response: null, error: '', pending: true, element: null };
    const controller = new AbortController();
    const requestState = { turnId: turn.id, controller, started: Date.now(), timer: null };
    state.inFlight = requestState;
    state.modeTouched = true;
    state.turns.push(turn);
    // In a one-column layout an open panel would keep the answer far down the page.
    if (compactLayout.matches && state.configOpen) setConfigOpen(false);
    renderTurn(turn);
    renderTools();
    renderAnswerModel();
    updateComposer();
    scrollToTurn(turn);
    announce(state.mode === 'search' ? '正在检索。' : '请求已发出，正在等待模型返回，可能需要一到两分钟。');
    requestState.timer = window.setInterval(() => {
      const elapsed = byId(`turn-${turn.id}-elapsed`);
      if (elapsed) elapsed.textContent = `已等待 ${Math.floor((Date.now() - requestState.started) / 1000)} 秒`;
    }, 1000);
    try {
      // rag and agent answered by a server-side model stream their text; if the stream
      // cannot even start, the same body goes once to the non-streaming endpoint.
      const streamed = !useBrowserModel && (state.mode === 'rag' || state.mode === 'agent')
        ? await streamChat(turn, sent, requestState, 180000) : null;
      let response = streamed || await postJSON('/api/chat', sent, { signal: controller.signal }, 180000);
      if (!response || typeof response.answer !== 'string' || !Array.isArray(response.sources) || !Array.isArray(response.steps)) throw new Error('回答数据不完整，无法展示可信的结果。问题已保留，请重试。');
      if (useBrowserModel) {
        if (!Array.isArray(response.warnings)) response.warnings = [];
        // Without evidence the server has already written the fixed "not enough" answer.
        response = response.browser_prompt ? await generateInBrowser(turn, response, requestState) : { ...response, mode: 'rag' };
      }
      turn.response = response;
      byId('question').value = '';
      resizeQuestion();
      announce(`${labels[response.mode] || labels[turn.request.mode]}已完成，返回 ${response.sources.length} 个来源。可在本轮回答下方核对原文。`);
    } catch (error) {
      turn.error = errorMessage(error);
      turn.canceled = error.name === 'AbortError';
      composerError(`${turn.error} 输入内容已保留。`);
    } finally {
      window.clearInterval(requestState.timer);
      turn.pending = false;
      state.inFlight = null;
      renderTurn(turn);
      renderTools();
      renderAnswerModel();
      updateComposer();
      scrollToTurn(turn);
      if (state.view === 'workspace' && !byId('question').disabled) byId('question').focus({ preventScroll: true });
    }
  }

  // POST /api/chat/stream, read as server-sent events. Resolves to the final response,
  // throws the API's own error, or resolves to null when the stream failed before any
  // event arrived, so the caller can fall back to /api/chat.
  async function streamChat(turn, body, requestState, timeoutMs) {
    if (typeof TextDecoder === 'undefined' || typeof ReadableStream === 'undefined') return null;
    const controller = requestState.controller;
    let timedOut = false;
    const timer = window.setTimeout(() => { timedOut = true; controller.abort(); }, timeoutMs);
    const stopped = () => {
      if (timedOut) return new Error('等待服务器超时。服务仍可能在处理该请求；请确认服务与模型配置，再重试。');
      const canceled = new Error('已停止生成。问题已保留，可以重试。');
      canceled.name = 'AbortError';
      return canceled;
    };
    let received = false;
    let final = null;
    let reader = null;
    try {
      let response;
      try {
        response = await fetch('/api/chat/stream', {
          method: 'POST', body: JSON.stringify(body), credentials: 'same-origin', cache: 'no-store', signal: controller.signal,
          headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
        });
      } catch (error) {
        if (controller.signal.aborted) throw stopped();
        return null;
      }
      if (!response.ok) {
        // A normal API error (JSON with a detail) is the answer; anything else falls back.
        let detail = '';
        try { detail = text((await response.json())?.detail); }
        catch (error) { if (controller.signal.aborted) throw stopped(); }
        if (!detail) return null;
        const error = new Error(detail);
        error.status = response.status;
        if (response.status === 401) showLogin('登录已过期，请重新登录。');
        throw error;
      }
      if (!response.body?.getReader || !text(response.headers.get('content-type')).startsWith('text/event-stream')) return null;
      reader = response.body.getReader();
      requestState.stopGeneration = () => controller.abort();
      turn.serverStream = true;
      turn.streamText = '';
      turn.streamSteps = [];
      turn.streamSources = [];
      renderTurn(turn);
      const decoder = new TextDecoder();
      let buffer = '';
      for (;;) {
        let chunk;
        try { chunk = await reader.read(); }
        catch (error) {
          if (controller.signal.aborted) throw stopped();
          if (!received) return null;
          throw new Error('回答流意外中断，没有收到完整回答。问题已保留，请重试。');
        }
        if (chunk.done) break;
        buffer += decoder.decode(chunk.value, { stream: true });
        let end;
        while ((end = buffer.indexOf('\n\n')) >= 0) {
          const block = buffer.slice(0, end);
          buffer = buffer.slice(end + 2);
          let name = '';
          let data = '';
          for (const line of block.split('\n')) {
            if (line.startsWith('event: ')) name = line.slice(7);
            else if (line.startsWith('data: ')) data += line.slice(6);
          }
          if (!name) continue; // a keep-alive comment
          let payload = null;
          try { payload = JSON.parse(data); } catch (error) { payload = null; }
          received = true;
          if (name === 'final') final = payload;
          else if (name === 'error') {
            const error = new Error(text(payload?.detail) || '问答暂时失败，请稍后重试。');
            error.status = Number(payload?.status) || 500;
            throw error;
          } else if (name === 'delta') {
            turn.streamText += text(payload?.text);
            const live = byId(`turn-${turn.id}-stream`);
            if (live) live.textContent = turn.streamText;
          } else if (name === 'step' && payload && typeof payload === 'object') {
            // Text written before a tool call is not the answer; the answer follows the step.
            turn.streamSteps.push(payload);
            turn.streamText = '';
            renderTurn(turn);
          } else if (name === 'sources' && Array.isArray(payload?.sources)) {
            turn.streamSources = payload.sources.filter(source => source && typeof source === 'object');
            renderTurn(turn);
          }
        }
      }
      if (!final) {
        if (!received) return null;
        throw new Error('回答流意外结束，没有收到完整回答。问题已保留，请重试。');
      }
      return final;
    } finally {
      window.clearTimeout(timer);
      requestState.stopGeneration = null;
      turn.streamText = undefined;
      turn.streamSteps = undefined;
      turn.streamSources = undefined;
      turn.serverStream = false;
      if (reader && !final) reader.cancel().catch(() => {});
    }
  }

  function renderTurn(turn) {
    if (!turn.element) {
      turn.element = node('article', 'chat-turn');
      turn.element.id = `turn-${turn.id}`;
      turn.element.setAttribute('aria-label', `第 ${turn.id} 轮对话`);
      byId('turn-list').append(turn.element);
    }
    const element = turn.element;
    element.replaceChildren();
    const question = node('div', 'turn-question');
    question.append(node('div', 'question-bubble', turn.message), node('span', 'turn-avatar', '我'));
    const header = node('div', 'answer-header');
    const avatar = node('span', 'answer-avatar');
    avatar.append(icon('island'));
    const responseMode = Object.hasOwn(labels, turn.response?.mode) ? turn.response.mode : turn.request.mode;
    header.append(avatar, node('span', 'answer-brand', '知屿'), node('span', 'answer-mode', labels[responseMode]));
    if (turn.response) {
      const duration = node('span', 'answer-duration');
      duration.append(icon('clock'), document.createTextNode(formatDuration(turn.response.duration_ms)));
      header.append(duration);
    }
    element.append(question, header);
    if (turn.pending && turn.streamText !== undefined) {
      // Tokens from the browser model or the server's answer stream: plain text while
      // streaming, then the normal answer path (citation links, warnings, sources) once
      // it is complete.
      const pending = node('div', 'request-progress');
      const content = node('div');
      if (turn.serverStream) content.append(node('strong', '', '正在生成回答…'), node('p', '', '回答边生成边显示；完成后会核对引用编号并列出来源。'));
      else content.append(node('strong', '', '浏览器模型正在生成…'), node('p', '', '在你的设备上运行，速度取决于显卡。小模型可能出错，请对照来源核对。'));
      const elapsed = node('span', 'request-time', `已等待 ${Math.floor((Date.now() - (state.inFlight?.started || Date.now())) / 1000)} 秒`);
      elapsed.id = `turn-${turn.id}-elapsed`;
      content.append(elapsed, button('停止生成', 'text-button', () => {
        if (state.inFlight?.turnId === turn.id) state.inFlight.stopGeneration?.();
      }, 'stop'));
      pending.append(node('span', 'spinner'), content);
      const live = node('div', 'answer-text is-streaming', turn.streamText);
      live.id = `turn-${turn.id}-stream`;
      live.setAttribute('aria-hidden', 'true');
      element.append(pending, live);
      if (turn.streamSteps?.length) element.append(createTrace(turn.streamSteps, turn.request.mode));
      if (turn.streamSources?.length) {
        const section = node('section', 'source-section');
        section.setAttribute('aria-label', '本轮检索到的来源');
        const sectionHead = node('div', 'source-section-head');
        sectionHead.append(icon('book'), node('h3', '', '检索到的来源'), node('span', '', `${turn.streamSources.length} 个来源`));
        const cards = turn.streamSources.map((source, index) => {
          const card = createSourceCard(turn, source, index);
          card.open = false;
          return card;
        });
        section.append(sectionHead, ...cards);
        element.append(section);
      }
      return;
    }
    if (turn.pending) {
      const pending = node('div', 'request-progress');
      const content = node('div');
      content.append(node('strong', '', turn.request.mode === 'search' ? '正在检索…' : '正在等待回答…'));
      content.append(node('p', '', turn.request.mode === 'search'
        ? '首次使用向量模型时需要先生成向量，可能较慢。'
        : '模型与工具调用可能需要 1–2 分钟。'));
      const elapsed = node('span', 'request-time', '已等待 0 秒');
      elapsed.id = `turn-${turn.id}-elapsed`;
      content.append(elapsed);
      const stop = button('停止等待', 'text-button', () => {
        if (state.inFlight?.turnId === turn.id) state.inFlight.controller.abort();
      }, 'stop');
      stop.title = '停止浏览器等待，不保证服务器立即停止处理';
      content.append(stop);
      pending.append(node('span', 'spinner'), content);
      element.append(pending);
      return;
    }
    if (turn.error) {
      const error = node('div', 'request-error');
      const title = node('h3');
      title.append(icon(turn.canceled ? 'info' : 'warning'), document.createTextNode(turn.canceled ? '已停止等待' : '这次请求没有完成'));
      const actions = node('div', 'request-error-actions');
      const retry = button('用当前配置重试', 'text-button', () => {
        if (state.inFlight) return;
        fillQuestion(turn.message);
        submitQuestion();
      }, 'refresh');
      actions.append(retry, button('查看连接与设置', 'text-button', () => showView('settings'), 'arrow'));
      error.append(title, node('p', '', turn.error), actions);
      element.append(error);
      return;
    }
    if (!turn.response) return;
    const response = turn.response;
    const sources = response.sources.filter(source => source && typeof source === 'object');
    const sourceElements = new Map();
    const sourceCards = sources.map((source, index) => {
      const card = createSourceCard(turn, source, index);
      if (typeof source.id === 'string') sourceElements.set(source.id, card);
      return card;
    });
    // The scope was empty: the server neither searched nor called a model.
    const emptyScope = response.scope_documents === 0;
    if (responseMode === 'search' && !emptyScope) {
      const disclaimer = node('div', 'answer-disclaimer');
      disclaimer.append(icon('search'), node('span', '', turn.request.retrieval === 'bm25'
        ? '未调用语言模型。以下是检索到的原文，不是模型生成的回答。'
        : `未调用语言模型。以下是检索到的原文；本轮的向量由 ${turn.embeddingSource || '服务器向量模型'} 生成。`));
      element.append(disclaimer);
    }
    if (turn.browserGenerated && response.model) {
      const disclaimer = node('div', 'answer-disclaimer');
      disclaimer.append(icon('info'), node('span', '', '由浏览器模型在你的设备上生成，服务器只做了检索。小模型可能答错或漏标来源，请对照下方片段核对。'));
      element.append(disclaimer);
    }
    const answer = node('div', 'answer-text');
    if (responseMode === 'search' && sources.length) {
      // Only the generated source label is clickable. Literal [Sx] inside document
      // text remains untouched, so a source cannot manufacture its own citations.
      answer.append(node('p', 'search-result-summary', `找到 ${sources.length} 个匹配片段。点击来源编号可查看完整片段。`));
      sources.forEach(source => {
        const excerpt = node('div', 'search-result-row');
        const heading = node('div', 'search-result-heading');
        appendCitedText(heading, `[${source.id}]`, sourceElements);
        heading.append(node('strong', '', text(source.title) || text(source.name)));
        const original = text(source.text);
        const passage = node('div', 'search-result-text');
        renderMarkdown(passage, original.slice(0, 220) + (original.length > 220 ? '…' : ''));
        excerpt.append(heading, passage);
        answer.append(excerpt);
      });
    } else if (responseMode === 'search') {
      answer.append(node('p', 'md-paragraph', response.answer));
    } else {
      renderMarkdown(answer, response.answer, sourceElements);
    }
    element.append(answer);
    if (Array.isArray(response.warnings)) response.warnings.filter(warning => typeof warning === 'string').forEach(warning => {
      element.append(node('p', 'response-warning', warning));
    });
    if (response.steps.length) element.append(createTrace(response.steps, responseMode));
    else if (!emptyScope) element.append(node('p', 'source-note', '服务器没有返回工具或检索记录。'));
    if (sources.length) {
      const section = node('section', 'source-section');
      section.setAttribute('aria-label', '这轮回答的来源与原文');
      const sectionHead = node('div', 'source-section-head');
      sectionHead.append(icon('book'), node('h3', '', '来源原文'), node('span', '', `${sources.length} 个来源`));
      const expand = button('展开全部', 'text-button', () => {
        const shouldOpen = sourceCards.some(card => !card.open);
        sourceCards.forEach(card => { card.open = shouldOpen; });
        expand.textContent = shouldOpen ? '收起全部' : '展开全部';
      });
      sectionHead.append(expand);
      section.append(sectionHead, ...sourceCards, node('p', 'source-note', '来源编号仅属于本轮回答。「已引用」只表示回答使用了该编号，不保证每个结论都正确。分数是检索排序分数，不是置信度。'));
      element.append(section);
    } else if (!emptyScope) {
      element.append(node('p', 'source-note', '本轮没有返回可核对的来源。可以换一种问法，或扩大检索范围。'));
    }
    const meta = node('div', 'turn-meta');
    meta.append(node('span', '', retrievalLabels[turn.request.retrieval] || turn.request.retrieval));
    if (turn.request.retrieval !== 'bm25' && turn.embeddingSource) meta.append(node('span', '', turn.embeddingSource));
    meta.append(node('span', '', responseMode === 'search' || emptyScope ? '未调用语言模型' : [turn.modelSource, text(response.model, '服务器模型')].filter(Boolean).join(' · ')));
    if (turn.request.metadata_filter) meta.append(node('span', 'turn-filter', `筛选 ${describeFilter(turn.request.metadata_filter)}`));
    if (Number.isFinite(response.scope_documents)) meta.append(node('span', '', `范围 ${pluralCount(response.scope_documents)} 篇文档`));
    if (response.usage && Number.isFinite(Number(response.usage.input_tokens)) && Number.isFinite(Number(response.usage.output_tokens))) {
      meta.append(node('span', '', `输入 ${pluralCount(response.usage.input_tokens)} / 输出 ${pluralCount(response.usage.output_tokens)} tokens`));
    }
    const copy = button('复制内容', 'text-button copy-answer', async () => {
      try {
        if (!navigator.clipboard?.writeText) throw new Error('当前浏览器未开放剪贴板权限，请直接选择回答文字复制。');
        await navigator.clipboard.writeText(response.answer);
        toast('已复制这轮回答内容。');
      } catch (error) { toast(errorMessage(error), true); }
    }, 'copy');
    meta.append(copy);
    element.append(meta);
  }

  // ---- A Markdown subset, rendered as DOM nodes ----
  // Model answers and document text are untrusted. Every node is made with createElement
  // and filled through textContent: no HTML string is ever parsed, a link never becomes an
  // anchor, and HTML in the source stays visible as literal text. Supported: headings,
  // paragraphs, lists, block quotes, fenced code, rules, bold, italic and inline code.
  // Anything else, including malformed input, falls through as plain text.
  const markdownLimits = { chars: 120000, blockDepth: 6, inlineDepth: 4, inlineChars: 20000, line: 2000 };
  const fencePattern = /^ {0,3}(`{3,}|~{3,})(.*)$/;
  const headingPattern = /^ {0,3}(#{1,6})[ \t]+(.+)$/;
  const rulePattern = /^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$/;
  const quotePattern = /^ {0,3}>[ \t]?(.*)$/;
  const listPattern = /^( {0,3})([-*+]|\d{1,9}[.)])[ \t]+(.*)$/;
  const escapablePattern = /[!-/:-@[-`{-~]/;
  const wordPattern = /[\p{L}\p{N}]/u;

  function renderMarkdown(target, content, citations = null) {
    // Leading tabs count as indentation, like four spaces each.
    const source = text(content).replace(/\r\n?/g, '\n').replace(/^\t+/gm, tabs => '    '.repeat(tabs.length));
    const parsed = source.slice(0, markdownLimits.chars);
    target.classList.add('markdown');
    appendBlocks(target, parsed.split('\n'), citations, 0);
    // Text beyond the limit is still shown, only not parsed.
    if (source.length > parsed.length) target.append(node('p', 'md-paragraph', source.slice(parsed.length)));
  }
  function leadingSpaces(line) {
    let count = 0;
    while (line[count] === ' ') count++;
    return count;
  }
  function startsBlock(line) {
    if (line.length > markdownLimits.line) return false;
    return fencePattern.test(line) || headingPattern.test(line) || rulePattern.test(line) || quotePattern.test(line) || listPattern.test(line);
  }
  function appendBlocks(target, lines, citations, depth) {
    let paragraph = [];
    const flush = () => {
      if (!paragraph.length) return;
      const element = node('p', 'md-paragraph');
      appendInline(element, paragraph.join('\n'), citations, 0);
      target.append(element);
      paragraph = [];
    };
    let index = 0;
    while (index < lines.length) {
      const line = lines[index];
      if (!line.trim()) { flush(); index++; continue; }
      // Very long lines and structures nested past the limit are kept as plain text.
      if (line.length > markdownLimits.line) { paragraph.push(line); index++; continue; }
      const fence = fencePattern.exec(line);
      if (fence && !(fence[1][0] === '`' && fence[2].includes('`'))) {
        flush();
        const closing = new RegExp(`^ {0,3}${fence[1][0]}{${fence[1].length},}[ \\t]*$`);
        const code = [];
        index++;
        // An unclosed fence runs to the end of the text, as in CommonMark.
        while (index < lines.length && !closing.test(lines[index])) code.push(lines[index++]);
        index++;
        const block = node('pre', 'md-code');
        block.append(node('code', '', code.join('\n')));
        target.append(block);
        continue;
      }
      if (depth >= markdownLimits.blockDepth) { paragraph.push(line); index++; continue; }
      const heading = headingPattern.exec(line);
      if (heading) {
        flush();
        let title = heading[2].trim();
        let end = title.length;
        while (end && title[end - 1] === '#') end--;
        if (end < title.length && (!end || /[ \t]/.test(title[end - 1]))) title = title.slice(0, end).trim();
        // Content headings sit below the page's own h1–h3, whatever level the text asked for.
        const element = node(`h${Math.min(6, heading[1].length + 3)}`, 'md-heading');
        appendInline(element, title, citations, 0);
        target.append(element);
        index++;
        continue;
      }
      if (rulePattern.test(line)) {
        flush();
        target.append(node('hr', 'md-rule'));
        index++;
        continue;
      }
      if (quotePattern.test(line)) {
        flush();
        const quoted = [];
        let match;
        while (index < lines.length && lines[index].length <= markdownLimits.line && (match = quotePattern.exec(lines[index]))) {
          quoted.push(match[1]);
          index++;
        }
        const element = node('blockquote', 'md-quote');
        appendBlocks(element, quoted, citations, depth + 1);
        target.append(element);
        continue;
      }
      const first = listPattern.exec(line);
      const ordered = Boolean(first) && /\d/.test(first[2]);
      const number = ordered ? Number(first[2].slice(0, -1)) : 1;
      // Inside a paragraph, "2024. …" or a bare "-" is a line of text, not a new list.
      if (first && !(paragraph.length && (number !== 1 || !first[3].trim()))) {
        flush();
        const list = node(ordered ? 'ol' : 'ul', 'md-list');
        if (number !== 1) list.start = number;
        while (index < lines.length) {
          const item = lines[index].length <= markdownLimits.line ? listPattern.exec(lines[index]) : null;
          if (!item || /\d/.test(item[2]) !== ordered) break;
          const width = item[1].length + item[2].length + 1;
          const body = [item[3]];
          index++;
          while (index < lines.length) {
            const next = lines[index];
            if (!next.trim()) {
              // A blank line stays in the item only when indented content follows it.
              let ahead = index + 1;
              while (ahead < lines.length && !lines[ahead].trim()) ahead++;
              if (ahead >= lines.length || leadingSpaces(lines[ahead]) < 2) break;
              body.push('');
              index++;
            } else if (leadingSpaces(next) >= 2) {
              body.push(next.slice(Math.min(leadingSpaces(next), width)));
              index++;
            } else if (startsBlock(next)) {
              break;
            } else {
              body.push(next);
              index++;
            }
          }
          const element = node('li');
          appendBlocks(element, body, citations, depth + 1);
          // A one-paragraph item needs no paragraph box of its own.
          if (element.childNodes.length === 1 && element.firstChild.nodeName === 'P') element.replaceChildren(...element.firstChild.childNodes);
          list.append(element);
          let ahead = index;
          while (ahead < lines.length && !lines[ahead].trim()) ahead++;
          const following = ahead < lines.length && lines[ahead].length <= markdownLimits.line ? listPattern.exec(lines[ahead]) : null;
          if (!following || /\d/.test(following[2]) !== ordered) break;
          index = ahead;
        }
        target.append(list);
        continue;
      }
      paragraph.push(line);
      index++;
    }
    flush();
  }
  // The closing delimiter of *…*, **…**, _…_ or __…__, or -1. `from` is always the end of
  // a delimiter run, so a failed search also rules out every later one (see `dead` below).
  function emphasisClose(content, from, char, size) {
    let index = from;
    while ((index = content.indexOf(char, index)) !== -1) {
      let run = 1;
      while (content[index + run] === char) run++;
      const before = content[index - 1];
      const after = content[index + run];
      const fits = size === 2 ? run >= 2 : run !== 2;
      if (fits && before !== undefined && !/\s/.test(before) && !(char === '_' && after !== undefined && wordPattern.test(after))) return index + run - size;
      index += run;
    }
    return -1;
  }
  function appendInline(target, content, citations, depth) {
    if (depth >= markdownLimits.inlineDepth || content.length > markdownLimits.inlineChars) {
      appendCitedText(target, content, citations);
      return;
    }
    // Delimiters with no closer in the rest of the text; keeps hostile input linear.
    const dead = new Set();
    let plain = '';
    let nextBracket = -2;
    const flush = () => {
      if (plain) appendCitedText(target, plain, citations);
      plain = '';
    };
    let index = 0;
    while (index < content.length) {
      const char = content[index];
      if (char === '\\' && index + 1 < content.length && escapablePattern.test(content[index + 1])) {
        plain += content[index + 1];
        index += 2;
      } else if (char === '`') {
        let run = 1;
        while (content[index + run] === '`') run++;
        let close = -1;
        if (!dead.has(`\`${run}`)) {
          let scan = index + run;
          while ((scan = content.indexOf('`', scan)) !== -1) {
            let length = 1;
            while (content[scan + length] === '`') length++;
            if (length === run) { close = scan; break; }
            scan += length;
          }
          if (close < 0) dead.add(`\`${run}`);
        }
        if (close < 0) { plain += content.slice(index, index + run); index += run; continue; }
        flush();
        let code = content.slice(index + run, close).replace(/\n/g, ' ');
        if (code.length > 2 && code.startsWith(' ') && code.endsWith(' ') && code.trim()) code = code.slice(1, -1);
        target.append(node('code', 'md-inline-code', code));
        index = close + run;
      } else if (char === '*' || char === '_') {
        let run = 1;
        while (content[index + run] === char) run++;
        const after = content[index + run];
        const before = content[index - 1];
        const opens = after !== undefined && !/\s/.test(after) && !(char === '_' && before !== undefined && wordPattern.test(before));
        const size = run >= 2 ? 2 : 1;
        const close = opens && !dead.has(char + size) ? emphasisClose(content, index + run, char, size) : -1;
        if (close < 0) {
          if (opens) dead.add(char + size);
          plain += content.slice(index, index + run);
          index += run;
          continue;
        }
        flush();
        const element = node(size === 2 ? 'strong' : 'em');
        appendInline(element, content.slice(index + size, close), citations, depth + 1);
        target.append(element);
        index = close + size;
      } else if (char === '[' || (char === '!' && content[index + 1] === '[')) {
        const open = char === '!' ? index + 1 : index;
        // Source labels such as [S1] belong to the citation pass, never to a link.
        const label = /^\[S\d+\]/.test(content.slice(open, open + 12)) ? -1
          : nextBracket >= open || nextBracket === -1 ? nextBracket : (nextBracket = content.indexOf(']', open + 1));
        const end = label > open && content[label + 1] === '(' && !dead.has(')') ? content.indexOf(')', label + 2) : -1;
        if (label > open && content[label + 1] === '(' && end < 0) dead.add(')');
        const address = end > 0 ? content.slice(label + 2, end) : '';
        if (end < 0 || label - open > 400 || address.length > 2000 || address.includes('\n')) {
          plain += char;
          index++;
          continue;
        }
        // Links and images are written out as text: the label, then where it points.
        flush();
        appendInline(target, content.slice(open + 1, label), citations, depth + 1);
        const destination = address.trim().split(/\s+/)[0].replace(/^<|>$/g, '');
        if (destination && destination !== content.slice(open + 1, label)) target.append(node('span', 'md-link-target', `（${destination}）`));
        index = end + 1;
      } else {
        plain += char;
        index++;
      }
    }
    flush();
  }

  // Plain text in which this turn's source labels become links to their source card.
  // Without `sourceElements` (document text) nothing is linked, so a source cannot
  // manufacture its own citations.
  function appendCitedText(target, content, sourceElements) {
    const plain = value => { if (value) target.append(document.createTextNode(value)); };
    if (!sourceElements) { plain(content); return; }
    const expression = /\[(S\d+)\]|\[来源未验证\]/g;
    let previous = 0;
    for (const match of content.matchAll(expression)) {
      plain(content.slice(previous, match.index));
      const source = sourceElements.get(match[1]);
      if (!match[1]) {
        // The server's (or the page's) replacement for a label that named no source.
        target.append(node('span', 'citation-unverified', match[0]));
      } else if (source) {
        const link = node('a', 'citation-link', match[1]);
        link.href = `#${source.id}`;
        link.setAttribute('aria-label', `查看本轮来源 ${match[1]} 的原文`);
        link.addEventListener('click', event => {
          event.preventDefault();
          source.open = true;
          source.classList.add('is-highlighted');
          $('summary', source).focus({ preventScroll: true });
          source.scrollIntoView({ behavior: reducedMotion.matches ? 'instant' : 'smooth', block: 'nearest' });
          window.setTimeout(() => source.classList.remove('is-highlighted'), 2600);
        });
        target.append(link);
      } else plain(match[0]);
      previous = match.index + match[0].length;
    }
    plain(content.slice(previous));
  }

  function createTrace(steps, mode) {
    const details = node('details', 'trace-details');
    const summary = node('summary');
    summary.append(icon(mode === 'agent' ? 'sliders' : 'search'), node('span', '', `${mode === 'agent' ? '工具执行记录' : '检索执行记录'} · ${steps.length} 项`), icon('chevron-down', 'trace-arrow'));
    const list = node('ol', 'trace-list');
    steps.forEach(step => {
      if (!step || typeof step !== 'object') return;
      const item = node('li');
      const heading = node('div', 'trace-step-head');
      heading.append(node('strong', '', text(step.label) || text(step.name) || '执行记录'));
      if (step.duration_ms !== undefined) heading.append(node('span', '', formatDuration(step.duration_ms)));
      if (step.count !== undefined) heading.append(node('span', '', `${pluralCount(step.count)} 项结果`));
      item.append(heading);
      let detail = text(step.detail);
      if (!detail && step.detail && typeof step.detail === 'object') detail = JSON.stringify(step.detail, null, 2);
      if (detail) item.append(node('p', 'trace-detail', detail));
      list.append(item);
    });
    details.append(summary, node('p', 'trace-hint', '来自服务器的可观察工具 / 检索活动，不是模型思维链。'), list);
    return details;
  }

  function createSourceCard(turn, source, index) {
    const card = node('details', 'source-card');
    card.id = `turn-${turn.id}-source-${index + 1}`;
    card.open = index === 0;
    const summary = node('summary');
    summary.append(node('span', 'source-id', text(source.id) || `来源 ${index + 1}`), node('span', 'source-title', text(source.title) || text(source.name) || '文档片段'));
    if (source.cited) summary.append(node('span', 'source-cited', '已引用'));
    summary.append(icon('chevron-down'));
    const body = node('div', 'source-body');
    const metadata = node('div', 'source-metadata');
    metadata.append(node('span', '', text(source.name)), node('span', '', `片段 ${Math.floor(nonnegative(source.chunk_index)) + 1}`));
    if (source.page !== null && source.page !== undefined) metadata.append(node('span', '', `第 ${source.page} 页`));
    if (typeof source.score === 'number' && Number.isFinite(source.score)) metadata.append(node('span', '', `检索分数 ${source.score.toFixed(3)}`));
    body.append(metadata);
    // The heading path is context the server adds, so it is labelled and kept out of the quote.
    if (text(source.section)) body.append(node('p', 'source-chapter', `所在章节：${text(source.section)}`));
    const excerpt = node('blockquote', 'source-excerpt');
    renderMarkdown(excerpt, text(source.text, '服务器未返回原文。'));
    body.append(excerpt);
    if (typeof source.document_id === 'string') body.append(button('阅读整篇文档', 'text-button source-open-document', () => openPreview(source.document_id, text(source.chunk_id)), 'book'));
    card.append(summary, body);
    return card;
  }

  function openDialog(id) {
    const dialog = byId(id);
    if (dialog.open) return;
    const trigger = document.activeElement;
    $$('dialog[open]').forEach(open => closeDialog(open.id));
    dialogTriggers.set(dialog, trigger);
    dialog.showModal();
  }
  function closeDialog(id) {
    const dialog = byId(id);
    if (id === 'confirm-dialog' && state.confirmBusy) return;
    if (dialog.open) dialog.close();
  }

  async function openPreview(id, highlightChunkId = '') {
    if (typeof id !== 'string' || !id) return;
    state.previewController?.abort();
    const request = ++state.previewRequest;
    const controller = new AbortController();
    state.previewController = controller;
    assign('preview-title', '文档预览');
    assign('preview-meta', '正在读取原文…');
    const body = byId('preview-body');
    body.replaceChildren();
    const loading = node('div', 'empty-state');
    loading.append(node('span', 'spinner'), node('h3', '', '正在打开文档'));
    body.append(loading);
    body.setAttribute('aria-busy', 'true');
    openDialog('preview-dialog');
    try {
      const result = await api(`/api/documents/${encodeURIComponent(id)}`, { signal: controller.signal });
      if (request !== state.previewRequest || !byId('preview-dialog').open) return;
      if (!result?.document || !Array.isArray(result.chunks)) throw new Error('文档内容格式不完整，请稍后重试。');
      assign('preview-title', documentTitle(result.document));
      assign('preview-meta', `${text(result.document.name)} · ${formatBytes(result.document.size)} · ${result.chunks.length} 个片段`);
      if (result.document.text_origin === 'reconstructed') byId('preview-meta').textContent += ' · 文本由旧版片段拼接重建，换行与分隔可能与原件不同';
      body.replaceChildren();
      const metadata = metadataEntries(result.document.metadata);
      if (metadata.length) {
        const section = node('section', 'preview-metadata');
        const list = node('dl');
        metadata.forEach(([key, value]) => {
          const row = node('div');
          row.append(node('dt', '', key), node('dd', '', value));
          list.append(row);
        });
        section.append(node('h3', 'preview-chunk-heading', '元数据'), list);
        body.append(section);
      }
      let highlight;
      result.chunks.forEach((chunk, index) => {
        const section = node('section', 'preview-chunk');
        const label = `片段 ${Math.floor(nonnegative(chunk.index, index)) + 1}${chunk.page !== null && chunk.page !== undefined ? ` · 第 ${chunk.page} 页` : ''}${text(chunk.section) ? ` · ${text(chunk.section)}` : ''}`;
        const passage = node('div', 'preview-chunk-text');
        renderMarkdown(passage, chunk.text);
        section.append(node('h3', 'preview-chunk-heading', label), passage);
        if (highlightChunkId && chunk.id === highlightChunkId) {
          section.classList.add('is-highlighted');
          highlight = section;
        }
        body.append(section);
      });
      if (!result.chunks.length) body.append(node('p', 'field-help', '这份文档没有可展示的文本片段。'));
      body.scrollTop = 0;
      if (highlight) window.requestAnimationFrame(() => highlight.scrollIntoView({ block: 'start', behavior: 'instant' }));
    } catch (error) {
      if (request !== state.previewRequest || error.name === 'AbortError') return;
      body.replaceChildren();
      const empty = node('div', 'empty-state');
      empty.append(icon('warning'), node('h3', '', error.status === 404 ? '这份文档已被删除' : '暂时无法打开文档'), node('p', '', errorMessage(error)));
      if (error.status !== 404) empty.append(button('重新打开', 'button button-secondary', () => openPreview(id, highlightChunkId), 'refresh'));
      body.append(empty);
      assign('preview-meta', '没有取得文档原文');
    } finally {
      if (request === state.previewRequest) body.removeAttribute('aria-busy');
    }
  }

  function confirmDelete(doc) {
    assign('confirm-title', '确认删除这份文档？');
    assign('confirm-description', `「${documentTitle(doc)}」将从知识库及检索索引中移除。\n此操作无法撤销，但你可以重新导入原文件。已有对话中的引用快照会保留。`);
    byId('confirm-glyph').replaceChildren(icon('trash'));
    assign('confirm-action', '确认删除');
    byId('confirm-action').className = 'button button-danger';
    byId('confirm-error').hidden = true;
    state.confirmAction = async () => {
      const result = await api(`/api/documents/${encodeURIComponent(doc.id)}`, { method: 'DELETE' });
      if (result?.deleted !== true) throw new Error('服务器没有确认删除成功，请刷新文档列表核对后重试。');
      toast(`已删除「${documentTitle(doc)}」。`);
      await Promise.all([loadDocuments(), loadStatus()]);
    };
    openDialog('confirm-dialog');
  }

  function confirmNewChat() {
    if (state.inFlight || !state.turns.length) return;
    assign('confirm-title', '开始新对话？');
    assign('confirm-description', '当前对话和输入草稿会从页面清除，无法恢复。文档与工作台配置不受影响。');
    byId('confirm-glyph').replaceChildren(icon('plus'));
    assign('confirm-action', '开始新对话');
    byId('confirm-action').className = 'button button-primary';
    byId('confirm-error').hidden = true;
    state.confirmAction = async () => {
      state.turns = [];
      byId('turn-list').replaceChildren();
      byId('question').value = '';
      hideComposerError();
      updateComposer();
      resizeQuestion();
      byId('conversation-scroll').scrollTop = 0;
      announce('已开始新对话，文档与工作台配置已保留。');
    };
    openDialog('confirm-dialog');
  }

  async function performConfirmation() {
    if (!state.confirmAction || state.confirmBusy) return;
    state.confirmBusy = true;
    const action = byId('confirm-action');
    const previousLabel = action.textContent;
    $$('button', byId('confirm-dialog')).forEach(element => { element.disabled = true; });
    action.textContent = '正在处理…';
    byId('confirm-error').hidden = true;
    byId('confirm-dialog').setAttribute('aria-busy', 'true');
    let completed = false;
    try {
      await state.confirmAction();
      completed = true;
    } catch (error) {
      assign('confirm-error', errorMessage(error));
      byId('confirm-error').hidden = false;
    } finally {
      state.confirmBusy = false;
      $$('button', byId('confirm-dialog')).forEach(element => { element.disabled = false; });
      action.textContent = previousLabel;
      byId('confirm-dialog').removeAttribute('aria-busy');
      if (completed) {
        closeDialog('confirm-dialog');
        if (!state.turns.length && state.view === 'workspace') byId('question').focus({ preventScroll: true });
      } else action.focus();
    }
  }

  async function seedDocuments() {
    if (state.seedBusy) return;
    state.seedBusy = true;
    $$('[data-seed]').forEach(element => { element.disabled = true; element.setAttribute('aria-busy', 'true'); });
    announce('正在载入示例文档，内容相同的不会重复导入。');
    try {
      const result = await api('/api/documents/seed', { method: 'POST' }, 60000);
      if (!Number.isFinite(result?.added) || !Number.isFinite(result?.skipped)) throw new Error('服务器未返回完整的导入结果，请刷新文档列表核对。');
      toast(`示例文档已处理：新增 ${result.added} 篇，${result.skipped} 篇已存在，未重复导入。`);
      await Promise.all([loadDocuments(), loadStatus()]);
    } catch (error) { toast(errorMessage(error), true); }
    finally {
      state.seedBusy = false;
      $$('[data-seed]').forEach(element => { element.disabled = false; element.removeAttribute('aria-busy'); });
    }
  }

  function enqueueFiles(files) {
    if (!files.length) return;
    const maxMB = nonnegative(state.status?.limits?.upload_mb, 10) || 10;
    files.forEach(file => {
      const extension = file.name.split('.').pop().toLowerCase();
      const item = { id: state.nextUploadId++, name: file.name, size: file.size, file, status: 'queued', message: '排队等待导入' };
      if (!['md', 'txt', 'pdf'].includes(extension)) {
        item.status = 'error';
        item.message = '不支持此文件格式。请选择 .md、.txt 或文字型 .pdf 文件。';
      } else if (!file.size) {
        item.status = 'error';
        item.message = '这是一个空文件，没有可索引的内容。';
      } else if (file.size > maxMB * 1024 * 1024) {
        item.status = 'error';
        item.message = `文件超过 ${maxMB} MB 限制，请拆分或压缩文本后再试。`;
      }
      if (item.status === 'error') item.file = null;
      state.uploads.push(item);
    });
    openDialog('upload-dialog');
    renderUploads();
    processUploads();
  }

  async function processUploads() {
    if (state.uploadRunning) return;
    state.uploadRunning = true;
    let changed = false;
    renderUploads();
    try {
      let item;
      while ((item = state.uploads.find(upload => upload.status === 'queued'))) {
        item.status = 'uploading';
        item.message = '正在上传并建立文本索引，请稍候…';
        renderUploads();
        const form = new FormData();
        form.append('file', item.file, item.name);
        try {
          const result = await api('/api/documents', { method: 'POST', body: form }, 120000);
          if (!result?.document || typeof result.duplicate !== 'boolean') throw new Error('导入结果格式不完整，请在文档资料库中核对该文件。');
          item.status = result.duplicate ? 'duplicate' : 'done';
          item.message = result.duplicate
            ? `内容已存在，未重复导入。已有文档：${documentTitle(result.document)}`
            : `已导入，建立 ${pluralCount(result.document.chunks)} 个文本片段。`;
          changed = true;
        } catch (error) {
          item.status = 'error';
          item.message = errorMessage(error);
        } finally {
          item.file = null;
          renderUploads();
        }
      }
    } finally {
      state.uploadRunning = false;
      renderUploads();
      announce('文件处理已完成。导入窗口保留了每个文件的结果。');
      if (changed) await Promise.all([loadDocuments(), loadStatus()]);
    }
  }

  function renderUploads() {
    const container = byId('upload-results');
    container.replaceChildren();
    const names = { queued: '排队中', uploading: '导入中', done: '已导入', duplicate: '已存在', error: '未导入' };
    state.uploads.forEach(item => {
      const row = node('li', `upload-result is-${item.status}`);
      row.append(icon(item.status === 'error' ? 'warning' : item.status === 'done' || item.status === 'duplicate' ? 'check' : 'file'));
      const content = node('div', 'upload-result-main');
      content.append(node('strong', 'upload-result-name', item.name), node('span', 'upload-result-detail', `${formatBytes(item.size)} · ${item.message}`));
      row.append(content, node('span', 'upload-result-status', names[item.status]));
      container.append(row);
    });
    byId('upload-result-heading').hidden = !state.uploads.length;
    byId('upload-history').hidden = !state.uploads.length;
    byId('clear-upload-results').disabled = !state.uploads.some(item => ['done', 'duplicate', 'error'].includes(item.status));
    const done = state.uploads.filter(item => item.status === 'done').length;
    const duplicate = state.uploads.filter(item => item.status === 'duplicate').length;
    const failed = state.uploads.filter(item => item.status === 'error').length;
    const pending = state.uploads.filter(item => ['queued', 'uploading'].includes(item.status)).length;
    assign('upload-summary', state.uploads.length
      ? `${pending ? `处理中，剩余 ${pending} 个文件。` : '处理完成。'} 已导入 ${done} 个 · 已存在 ${duplicate} 个 · 未导入 ${failed} 个。每个文件的结果会保留到手动清除或刷新页面。`
      : '扫描件或图片型 PDF 不含可提取的文字，暂不支持。');
    assign('header-upload-label', state.uploadRunning && pending ? `导入中 · ${pending}` : '导入文档');
    assign('upload-footer-note', state.uploadRunning && pending ? '可以关闭窗口；导入会继续。刷新或离开页面会中断等待。' : '重复内容会自动跳过，不会重复建立索引。');
  }

  function installDropzone(zone) {
    let depth = 0;
    const hasFiles = event => Array.from(event.dataTransfer?.types || []).includes('Files');
    zone.addEventListener('dragenter', event => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      depth++;
      zone.classList.add('is-dragover');
    });
    zone.addEventListener('dragover', event => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = 'copy';
    });
    zone.addEventListener('dragleave', event => {
      if (!hasFiles(event)) return;
      depth = Math.max(0, depth - 1);
      if (!depth) zone.classList.remove('is-dragover');
    });
    zone.addEventListener('drop', event => {
      event.preventDefault();
      depth = 0;
      zone.classList.remove('is-dragover');
      enqueueFiles(Array.from(event.dataTransfer?.files || []));
    });
  }

  function bindEvents() {
    $$('[data-view]').forEach(element => element.addEventListener('click', () => showView(element.dataset.view)));
    $('.brand').addEventListener('click', event => { event.preventDefault(); showView('workspace'); });
    const readRoute = () => showView(window.location.hash.slice(1), { updateHash: false, focus: false });
    window.addEventListener('popstate', readRoute);
    window.addEventListener('hashchange', readRoute);
    $$('[data-mode]').forEach(tab => {
      tab.addEventListener('click', () => setMode(tab.dataset.mode));
      tab.addEventListener('keydown', event => {
        const tabs = $$('[data-mode]').filter(item => modeAvailable(item.dataset.mode));
        const index = tabs.indexOf(tab);
        let next;
        if (event.key === 'ArrowRight') next = (index + 1) % tabs.length;
        else if (event.key === 'ArrowLeft') next = (index + tabs.length - 1) % tabs.length;
        else if (event.key === 'Home') next = 0;
        else if (event.key === 'End') next = tabs.length - 1;
        else return;
        event.preventDefault();
        if (!state.inFlight) { setMode(tabs[next].dataset.mode); tabs[next].focus(); }
      });
    });
    byId('answer-model').addEventListener('change', event => setAnswerModel(event.target.value));
    byId('browser-model-load').addEventListener('click', loadBrowserModel);
    byId('browser-model-cancel').addEventListener('click', () => releaseBrowserModel('已取消下载；已完成的部分保留在浏览器缓存中。'));
    byId('browser-model-unload').addEventListener('click', () => releaseBrowserModel('已卸载浏览器模型并释放显存；缓存的模型文件仍在浏览器中。'));
    byId('visitor-provider').addEventListener('change', visitorProviderChanged);
    ['visitor-api-key', 'visitor-model'].forEach(id => byId(id).addEventListener('input', visitorFieldChanged));
    byId('visitor-remember').addEventListener('change', visitorFieldChanged);
    byId('embedding-model').addEventListener('change', event => setEmbeddingModel(event.target.value));
    byId('embedding-api-key').addEventListener('input', embeddingFieldChanged);
    byId('embedding-remember').addEventListener('change', embeddingFieldChanged);
    byId('retrieval').addEventListener('change', event => setRetrieval(event.target.value));
    byId('top-k').addEventListener('input', event => { assign('top-k-output', event.target.value); updateComposerSummary(); });
    $$('input[name="scope-mode"]').forEach(input => input.addEventListener('change', () => {
      state.scope = input.value;
      renderScope();
      hideComposerError();
    }));
    byId('scope-filter-clear').addEventListener('click', clearFilter);
    byId('composer-summary').addEventListener('click', () => revealConfig(byId('retrieval')));
    byId('config-toggle').addEventListener('click', () => setConfigOpen(!state.configOpen));
    byId('config-close').addEventListener('click', () => {
      setConfigOpen(false);
      byId('config-toggle').focus();
    });
    compactLayout.addEventListener('change', placeConfig);
    $$('[data-prompt]').forEach(prompt => prompt.addEventListener('click', () => fillQuestion(prompt.dataset.prompt)));
    byId('chat-form').addEventListener('submit', event => { event.preventDefault(); submitQuestion(); });
    byId('question').addEventListener('input', () => { hideComposerError(); resizeQuestion(); updateComposer(); });
    byId('question').addEventListener('keydown', event => {
      if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
        event.preventDefault();
        submitQuestion();
      }
    });
    byId('new-chat').addEventListener('click', confirmNewChat);
    byId('library-filter').addEventListener('input', renderLibrary);
    byId('library-type').addEventListener('change', renderLibrary);
    byId('refresh-library').addEventListener('click', () => loadDocuments({ feedback: true }));
    byId('refresh-status').addEventListener('click', () => loadStatus({ feedback: true }));
    byId('status-notice-action').addEventListener('click', () => state.statusError ? loadStatus({ feedback: true }) : showView('settings'));
    $$('[data-seed]').forEach(element => element.addEventListener('click', seedDocuments));
    $$('[data-upload-picker]').forEach(element => element.addEventListener('click', () => byId('file-input').click()));
    byId('upload-history').addEventListener('click', () => openDialog('upload-dialog'));
    byId('file-input').addEventListener('change', event => {
      enqueueFiles(Array.from(event.target.files || []));
      event.target.value = '';
    });
    byId('clear-upload-results').addEventListener('click', () => {
      state.uploads = state.uploads.filter(item => ['queued', 'uploading'].includes(item.status));
      renderUploads();
    });
    installDropzone(byId('library-dropzone'));
    installDropzone(byId('upload-dropzone'));
    $$('[data-close-dialog]').forEach(element => element.addEventListener('click', () => closeDialog(element.dataset.closeDialog)));
    byId('confirm-action').addEventListener('click', performConfirmation);
    $$('dialog').forEach(dialog => {
      dialog.addEventListener('cancel', event => {
        if (dialog.id === 'confirm-dialog' && state.confirmBusy) event.preventDefault();
      });
      dialog.addEventListener('click', event => {
        if (event.target !== dialog) return;
        const rect = dialog.getBoundingClientRect();
        if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) closeDialog(dialog.id);
      });
      dialog.addEventListener('close', () => {
        if (dialog.id === 'preview-dialog') {
          state.previewController?.abort();
          state.previewRequest++;
        }
        if (dialog.id === 'confirm-dialog') state.confirmAction = null;
        const trigger = dialogTriggers.get(dialog);
        if (!$$('dialog[open]').length) {
          if (trigger?.isConnected && !trigger.disabled && trigger.getClientRects().length) trigger.focus({ preventScroll: true });
          else {
            (state.view === 'library' ? byId('refresh-library') : byId('page-title')).focus({ preventScroll: true });
          }
        }
        dialogTriggers.delete(dialog);
      });
      // Native modal dialogs already trap focus; this also explicitly covers custom focusable content.
      dialog.addEventListener('keydown', event => {
        if (event.key !== 'Tab') return;
        const focusable = $$('button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), summary, [tabindex]:not([tabindex="-1"])', dialog).filter(element => element.getClientRects().length);
        if (!focusable.length) { event.preventDefault(); dialog.focus(); return; }
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
        else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
      });
    });
    window.addEventListener('resize', fitChatCard);
    window.addEventListener('beforeunload', event => {
      if (state.inFlight || state.uploadRunning) { event.preventDefault(); event.returnValue = ''; }
    });
  }

  bindEvents();
  placeConfig();
  showView(window.location.hash.slice(1), { updateHash: false, focus: false });
  renderAnswerModel();
  renderMode();
  renderTools();
  renderScope();
  updateComposer();
  boot();
})();

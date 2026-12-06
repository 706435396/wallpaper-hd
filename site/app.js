/* 壁纸星河：分批加载 + LQIP + 灯箱按需加载 */
(function () {
  "use strict";

  var I18N = window.WALLPAPER_I18N;
  var IMG_BASE = (window.IMG_BASE || "").replace(/\/+$/, "");
  function imgURL(path) {
    return IMG_BASE ? IMG_BASE + "/" + path : path;
  }
  function catalogURL() {
    if (state.orientation === "v") return window.CATALOG_VERTICAL_FILE || "data/catalog-vertical.json";
    return window.CATALOG_FILE || "data/catalog.json";
  }
  var LANG_KEY = "wallpaper-galaxy-lang";
  var FAV_KEY = "wallpaper-galaxy-favs";
  var RENDER_CHUNK = 60;          // 每批挂载 60 个卡片
  var PREFETCH_MARGIN = "800px 0px";

  var state = {
    lang: "en",
    catalog: null,
    items: [],                    // 当前筛选结果
    allLoaded: [],                // 已加载的所有条目（缓存）
    loadedBatches: {},            // batch file -> true
    rendered: 0,                  // 已渲染到 items 的位置
    orientation: "h",             // h = 16:9 横版，v = 9:16 竖版
    loadToken: 0,                 // 防止快速切换时旧请求覆盖新结果
    style: "all",
    query: "",
    favoritesOnly: false,
    favorites: {},
    loadingBatch: false,
    rendering: false,
    currentIndex: -1
  };

  var el = {
    grid: document.getElementById("galleryGrid"),
    sentinel: document.getElementById("sentinel"),
    loader: document.getElementById("loader"),
    loaderText: document.getElementById("loaderText"),
    empty: document.getElementById("emptyState"),
    emptyText: document.getElementById("emptyText"),
    resultCount: document.getElementById("resultCount"),
    orientH: document.getElementById("orientH"),
    orientV: document.getElementById("orientV"),
    styleChips: document.getElementById("styleChips"),
    search: document.getElementById("searchInput"),
    langSelect: document.getElementById("langSelect"),
    themeBtn: document.getElementById("themeBtn"),
    randomBtn: document.getElementById("randomBtn"),
    loadMoreBtn: document.getElementById("loadMoreBtn"),
    lightbox: document.getElementById("lightbox"),
    lbImage: document.getElementById("lightboxImage"),
    lbTitle: document.getElementById("lbTitle"),
    lbCounter: document.getElementById("lbCounter"),
    lbPrev: document.getElementById("lbPrev"),
    lbNext: document.getElementById("lbNext"),
    lbFav: document.getElementById("lbFav"),
    lbCopy: document.getElementById("lbCopy"),
    lbDownload: document.getElementById("lbDownload")
  };

  function $(id) { return document.getElementById(id); }
  function t(key) {
    var lang = I18N.ui[state.lang] || I18N.ui.en;
    return lang[key] || I18N.ui.en[key] || key;
  }
  function escapeHTML(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function labelFor(item) {
    if (state.lang === "zh" && item.titleZh) return item.titleZh;
    return item.title || item.id;
  }

  // ---------- 语言 ----------
  function detectLanguage() {
    try {
      var saved = localStorage.getItem(LANG_KEY);
      if (saved && I18N.ui[saved]) return saved;
    } catch (e) {}
    var params = new URLSearchParams(location.search);
    var q = (params.get("lang") || "").toLowerCase();
    if (q && I18N.ui[q]) return q;
    var nav = (navigator.language || "en").toLowerCase();
    var short = nav.slice(0, 2);
    if (I18N.ui[short]) return short;
    return "en";
  }
  function initLanguage() {
    state.lang = detectLanguage();
    var keys = Object.keys(I18N.langNames);
    el.langSelect.innerHTML = keys.map(function (k) {
      return '<option value="' + k + '">' + escapeHTML(I18N.langNames[k]) + "</option>";
    }).join("");
    el.langSelect.value = state.lang;
    el.langSelect.addEventListener("change", function () {
      state.lang = this.value;
      try { localStorage.setItem(LANG_KEY, state.lang); } catch (e) {}
      applyLanguage();
      renderStyleChips();
      applyFilter();
    });
  }
  function applyLanguage() {
    var lang = I18N.ui[state.lang] || I18N.ui.en;
    document.documentElement.lang = state.lang;
    document.querySelectorAll("[data-i18n]").forEach(function (node) {
      var key = node.getAttribute("data-i18n");
      if (lang[key]) node.textContent = lang[key];
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach(function (node) {
      var key = node.getAttribute("data-i18n-placeholder");
      if (lang[key]) node.placeholder = lang[key];
    });
    document.querySelectorAll("[data-i18n-title]").forEach(function (node) {
      var key = node.getAttribute("data-i18n-title");
      if (lang[key]) node.title = lang[key];
    });
    document.querySelectorAll("[data-i18n-aria]").forEach(function (node) {
      var key = node.getAttribute("data-i18n-aria");
      if (lang[key]) node.setAttribute("aria-label", lang[key]);
    });
    el.loaderText.textContent = t("loadingMore");
    el.emptyText.textContent = state.favoritesOnly ? t("noFavorites") : t("noResults");
    updateCount();
  }

  // ---------- 主题 ----------
  function initTheme() {
    var saved = "dark";
    try { saved = localStorage.getItem("wallpaper-galaxy-theme") || "dark"; } catch (e) {}
    document.documentElement.setAttribute("data-theme", saved);
    el.themeBtn.addEventListener("click", function () {
      var next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try { localStorage.setItem("wallpaper-galaxy-theme", next); } catch (e) {}
    });
  }

  // ---------- 收藏 ----------
  function loadFavorites() {
    try { state.favorites = JSON.parse(localStorage.getItem(FAV_KEY) || "{}") || {}; }
    catch (e) { state.favorites = {}; }
  }
  function toggleFav(id) {
    if (state.favorites[id]) delete state.favorites[id];
    else state.favorites[id] = true;
    try { localStorage.setItem(FAV_KEY, JSON.stringify(state.favorites)); } catch (e) {}
    document.querySelectorAll('.card-heart[data-id="' + id + '"]').forEach(function (btn) {
      var on = !!state.favorites[id];
      btn.classList.toggle("active", on);
      btn.textContent = on ? "♥" : "♡";
    });
    if (state.currentIndex >= 0) updateLbFav();
    if (state.favoritesOnly) applyFilter();
  }

  // ---------- 风格 chips（唯一筛选维度） ----------
  function renderStyleChips() {
    var styles = state.catalog ? Object.keys(state.catalog.styles || {}) : [];
    // 按数量降序，让大类在前
    if (state.catalog && state.catalog.styles) {
      styles.sort(function (a, b) { return state.catalog.styles[b] - state.catalog.styles[a]; });
    }
    var html = '<button class="chip' + (state.style === "all" && !state.favoritesOnly ? " active" : "") + '" data-style="all">' + escapeHTML(t("all")) + "</button>";
    styles.forEach(function (s) {
      html += '<button class="chip' + (state.style === s && !state.favoritesOnly ? " active" : "") + '" data-style="' + escapeHTML(s) + '">' +
        escapeHTML(I18N.styleLabel(s, state.lang)) + "</button>";
    });
    html += '<button class="chip' + (state.favoritesOnly ? " active" : "") + '" data-style="__fav">' + escapeHTML(t("favorites")) + "</button>";
    el.styleChips.innerHTML = html;
    el.styleChips.querySelectorAll(".chip").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var value = this.getAttribute("data-style");
        if (value === "__fav") {
          state.favoritesOnly = !state.favoritesOnly;
        } else {
          state.style = value;
          state.favoritesOnly = false;
        }
        renderStyleChips();
        applyFilter();
        window.scrollTo({ top: document.getElementById("gallery").offsetTop - 60, behavior: "smooth" });
      });
    });
  }

  // ---------- 横竖版切换 ----------
  function updateOrientationButtons() {
    el.orientH.classList.toggle("active", state.orientation === "h");
    el.orientV.classList.toggle("active", state.orientation === "v");
    el.grid.classList.toggle("is-vertical", state.orientation === "v");
  }
  function loadCatalogForCurrentOrientation() {
    var token = ++state.loadToken;
    state.catalog = null;
    state.items = [];
    state.allLoaded = [];
    state.loadedBatches = {};
    state.rendered = 0;
    state.style = "all";
    state.favoritesOnly = false;
    state.loadingBatch = false;
    state.rendering = false;
    state.currentIndex = -1;
    el.grid.innerHTML = "";
    el.empty.hidden = true;
    renderStyleChips();
    el.loader.hidden = false;
    return fetchJSON(catalogURL()).then(function (catalog) {
      if (token !== state.loadToken) return null;
      state.catalog = catalog;
      renderStyleChips();
      return loadBatch(0);
    }).then(function () {
      if (token !== state.loadToken) return;
      el.loader.hidden = true;
      applyFilter();
    }).catch(function () {
      if (token !== state.loadToken) return;
      el.loader.hidden = true;
      el.empty.hidden = false;
      el.emptyText.textContent = t("errorLoad");
    });
  }
  function initOrientation() {
    el.orientH.addEventListener("click", function () {
      if (state.orientation === "h") return;
      state.orientation = "h";
      updateOrientationButtons();
      loadCatalogForCurrentOrientation();
    });
    el.orientV.addEventListener("click", function () {
      if (state.orientation === "v") return;
      state.orientation = "v";
      updateOrientationButtons();
      loadCatalogForCurrentOrientation();
    });
    updateOrientationButtons();
  }

  // ---------- 元数据加载 ----------
  function fetchJSON(url) {
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status + " for " + url);
      return r.json();
    });
  }
  function loadBatch(i) {
    var name = state.catalog.batches[i].file;
    if (state.loadedBatches[name]) return Promise.resolve([]);
    return fetchJSON("data/" + name).then(function (list) {
      state.loadedBatches[name] = true;
      state.allLoaded = state.allLoaded.concat(list);
      return list;
    });
  }
  function ensureAllBatches() {
    var chain = Promise.resolve();
    for (var i = 0; i < state.catalog.batches.length; i++) {
      (function (idx) {
        chain = chain.then(function () { return loadBatch(idx); });
      })(i);
    }
    return chain;
  }

  // ---------- 筛选与渲染 ----------
  function applyFilter() {
    state.query = (el.search.value || "").trim().toLowerCase();
    state.items = state.allLoaded.filter(function (item) {
      if (state.favoritesOnly && !state.favorites[item.id]) return false;
      if (state.style !== "all" && item.style !== state.style) return false;
      if (state.query) {
        var hay = (item.title + " " + (item.titleZh || "") + " " + (item.style || "") + " " +
          I18N.styleLabel(item.style, state.lang)).toLowerCase();
        if (hay.indexOf(state.query) === -1) return false;
      }
      return true;
    });
    state.rendered = 0;
    el.grid.innerHTML = "";
    el.empty.hidden = true;
    renderChunk();
    updateCount();
    if (state.items.length === 0 && allBatchesLoaded()) {
      el.empty.hidden = false;
    }
  }
  function allBatchesLoaded() {
    return state.catalog && Object.keys(state.loadedBatches).length >= state.catalog.batches.length;
  }
  function updateCount() {
    el.resultCount.textContent = state.items.length.toLocaleString();
  }
  function renderChunk() {
    if (state.rendering) return;
    if (state.rendered >= state.items.length) return;
    state.rendering = true;
    var end = Math.min(state.rendered + RENDER_CHUNK, state.items.length);
    var frag = document.createDocumentFragment();
    for (var i = state.rendered; i < end; i++) {
      frag.appendChild(buildCard(state.items[i], i));
    }
    el.grid.appendChild(frag);
    state.rendered = end;
    state.rendering = false;
    updateCount();
  }
  function buildCard(item, index) {
    var isV = item.orientation === "v";
    var card = document.createElement("article");
    card.className = "card" + (isV ? " v" : " h");
    card.dataset.index = index;
    var favOn = !!state.favorites[item.id];
    card.innerHTML =
      '<div class="lqip" style="background-image:url(' + item.lqip + ')"></div>' +
      '<img src="' + escapeHTML(imgURL(item.thumb)) + '" alt="' + escapeHTML(labelFor(item)) +
      '" loading="lazy" decoding="async" width="' + (isV ? "360" : "640") +
      '" height="' + (isV ? "640" : "360") + '">' +
      '<div class="card-overlay"></div>' +
      '<div class="card-info"><strong>' + escapeHTML(labelFor(item)) + "</strong><span>" +
      escapeHTML(I18N.styleLabel(item.style, state.lang)) + "</span></div>" +
      '<button class="card-heart' + (favOn ? " active" : "") + '" data-id="' + escapeHTML(item.id) +
      '" aria-label="Favorite">' + (favOn ? "♥" : "♡") + "</button>";
    var img = card.querySelector("img");
    img.addEventListener("load", function () {
      this.classList.add("loaded");
      var lq = this.parentNode.querySelector(".lqip");
      if (lq) lq.remove();
    });
    card.addEventListener("click", function (e) {
      if (e.target.closest(".card-heart")) return;
      openLightbox(parseInt(this.dataset.index, 10));
    });
    card.querySelector(".card-heart").addEventListener("click", function (e) {
      e.stopPropagation();
      toggleFav(this.getAttribute("data-id"));
    });
    return card;
  }

  // ---------- 滚动加载更多 ----------
  function loadMore() {
    if (state.loadingBatch || !state.catalog) return;
    if (state.rendered < state.items.length) {
      renderChunk();
      return;
    }
    var idx = Object.keys(state.loadedBatches).length;
    if (idx >= state.catalog.batches.length) {
      el.loader.hidden = true;
      el.loadMoreBtn.hidden = true;
      if (state.items.length === 0) el.empty.hidden = false;
      return;
    }
    state.loadingBatch = true;
    el.loader.hidden = false;
    loadBatch(idx).then(function (newItems) {
      state.loadingBatch = false;
      el.loader.hidden = true;
      applyFilter();
      if (newItems.length === 0) el.loadMoreBtn.hidden = false;
    }).catch(function () {
      state.loadingBatch = false;
      el.loader.hidden = true;
      el.loadMoreBtn.hidden = false;
    });
  }
  function initObserver() {
    if ("IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (entries) {
        if (entries[0].isIntersecting) loadMore();
      }, { rootMargin: PREFETCH_MARGIN });
      io.observe(el.sentinel);
    }
    el.loadMoreBtn.addEventListener("click", loadMore);
  }

  // ---------- 灯箱 ----------
  function openLightbox(index) {
    if (index < 0 || index >= state.items.length) return;
    state.currentIndex = index;
    el.lightbox.hidden = false;
    el.lightbox.classList.toggle("portrait", state.items[index].orientation === "v");
    document.body.classList.add("is-locked");
    showLightboxItem();
    prefetchNeighbors();
  }
  function closeLightbox() {
    el.lightbox.hidden = true;
    state.currentIndex = -1;
    document.body.classList.remove("is-locked");
  }
  function showLightboxItem() {
    var item = state.items[state.currentIndex];
    if (!item) return;
    el.lbImage.src = imgURL(item.full);   // 点开才请求原图
    el.lbImage.alt = labelFor(item);
    el.lbTitle.textContent = labelFor(item);
    el.lbCounter.textContent = (state.currentIndex + 1).toLocaleString() + " " + t("of") + " " + state.items.length.toLocaleString() + " · " +
      I18N.styleLabel(item.style, state.lang);
    el.lbDownload.href = imgURL(item.full);
    el.lbDownload.setAttribute("download", (item.title || "wallpaper").replace(/[\\/:*?"<>|#]/g, "-") + "-" + item.id + ".webp");
    updateLbFav();
  }
  function updateLbFav() {
    var item = state.items[state.currentIndex];
    if (!item) return;
    var on = !!state.favorites[item.id];
    el.lbFav.textContent = on ? "♥" : "♡";
  }
  function prefetchNeighbors() {
    [state.currentIndex - 1, state.currentIndex + 1].forEach(function (i) {
      if (i < 0 || i >= state.items.length) return;
      var pre = new Image();
      pre.src = imgURL(state.items[i].full);
    });
  }
  function step(delta) {
    var next = state.currentIndex + delta;
    if (next < 0 || next >= state.items.length) return;
    state.currentIndex = next;
    showLightboxItem();
    prefetchNeighbors();
    var card = el.grid.querySelector('.card[data-index="' + next + '"]');
    if (card) card.scrollIntoView({ block: "nearest" });
  }
  function initLightbox() {
    el.lbPrev.addEventListener("click", function () { step(-1); });
    el.lbNext.addEventListener("click", function () { step(1); });
    el.lbFav.addEventListener("click", function () {
      var item = state.items[state.currentIndex];
      if (item) toggleFav(item.id);
    });
    el.lbCopy.addEventListener("click", function () {
      var item = state.items[state.currentIndex];
      if (!item) return;
      var url = location.origin + location.pathname + "#" + item.id;
      if (navigator.clipboard) navigator.clipboard.writeText(url);
      el.lbCopy.textContent = t("copied");
      setTimeout(function () { el.lbCopy.textContent = t("copyLink"); }, 1800);
    });
    el.lightbox.querySelectorAll("[data-close]").forEach(function (node) {
      node.addEventListener("click", closeLightbox);
    });
    document.addEventListener("keydown", function (e) {
      if (el.lightbox.hidden) return;
      if (e.key === "Escape") closeLightbox();
      else if (e.key === "ArrowLeft") step(-1);
      else if (e.key === "ArrowRight") step(1);
    });
    el.randomBtn.addEventListener("click", function () {
      if (!state.catalog) return;
      var max = Math.min(state.catalog.total, 2000);
      var n = Math.floor(Math.random() * max);
      var idx = n;
      function go() {
        openLightbox(Math.min(idx, state.items.length - 1));
      }
      var needed = Math.floor(n / state.catalog.batchSize) + 1;
      var chain = Promise.resolve();
      for (var i = Object.keys(state.loadedBatches).length; i < needed; i++) {
        (function (k) { chain = chain.then(function () { return loadBatch(k); }); })(i);
      }
      chain.then(function () {
        var match = n < state.items.length ? n : 0;
        openLightbox(match);
      });
    });
  }

  // ---------- 搜索 ----------
  var searchTimer = null;
  function initSearch() {
    el.search.addEventListener("input", function () {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(function () {
        if (!state.query && el.search.value.trim()) {
          el.loader.hidden = false;
          ensureAllBatches().then(function () {
            el.loader.hidden = true;
            applyFilter();
          });
        } else {
          applyFilter();
        }
      }, 220);
    });
  }

  // ---------- 启动 ----------
  function init() {
    initLanguage();
    initTheme();
    loadFavorites();
    applyLanguage();
    initLightbox();
    initSearch();
    initObserver();
    initOrientation();
    loadCatalogForCurrentOrientation();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();

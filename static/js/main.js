/* AgentRCA project page: theme toggle, citations, tabs, ablation tables, trace replay, BibTeX copy. */
(function () {
  'use strict';

  /* ---------- Theme ---------- */
  var root = document.documentElement;
  var media = window.matchMedia('(prefers-color-scheme: dark)');
  function currentTheme() {
    return root.dataset.theme || (media.matches ? 'dark' : 'light');
  }
  document.getElementById('themeToggle').addEventListener('click', function () {
    var next = currentTheme() === 'dark' ? 'light' : 'dark';
    root.dataset.theme = next;
    try { localStorage.setItem('theme', next); } catch (e) {}
  });

  /* ---------- Citations ----------
     Numbers come from the order of items in the References list (#refList),
     so reordering or adding a reference renumbers every [n] on the page. */
  var REF_NUM = {};
  document.querySelectorAll('#refList > li').forEach(function (li, i) {
    REF_NUM[li.id.replace(/^ref-/, '')] = i + 1;
  });
  function cite(key) {
    var a = document.createElement('a');
    a.className = 'cite';
    a.href = '#ref-' + key;
    a.textContent = '[' + (REF_NUM[key] || '?') + ']';
    return a;
  }
  // Append text to a node, turning {key} tokens into citation links.
  function appendRich(node, text) {
    text.replace(/\s+(\{[a-z0-9]+\})/g, '$1').split(/(\{[a-z0-9]+\})/).forEach(function (part) {
      var m = /^\{([a-z0-9]+)\}$/.exec(part);
      node.appendChild(m ? cite(m[1]) : document.createTextNode(part));
    });
    return node;
  }
  document.querySelectorAll('a.cite[data-ref]').forEach(function (a) {
    a.href = '#ref-' + a.dataset.ref;
    a.textContent = '[' + (REF_NUM[a.dataset.ref] || '?') + ']';
  });

  function el(tag, attrs, text) {
    var n = document.createElement(tag);
    if (attrs) for (var k in attrs) n.setAttribute(k, attrs[k]);
    if (text != null) n.textContent = text;
    return n;
  }

  /* ---------- Ablation data (from the paper) ----------
     Each row: [label, values..., options]. Values are Top-1 / Top-2 accuracy (%), mean of three runs;
     null = not reported. Options: ours (default configuration), ref (citation key),
     tag (small label), sep (dashed separator above the row). */
  var TABLES = {
    ablations: [
      {
        id: 'knowledge',
        label: 'Engineering knowledge',
        first: 'Prompt content',
        groups: ['DeepSeek-V4.1-Flash', 'Qwen3-30B-A3B'],
        note: '† Zero-shot prompt plus extra rules for common misdiagnoses, written after inspecting errors on labeled evaluation windows. Technical documentation replaces the structured system and fault descriptions with the full technical report.',
        datasets: {
          PRONTO: [
            ['No tool-usage guidance', 86.0, 96.2, null, null],
            ['Zero-shot prompt', 90.8, 98.7, 78.4, 86.7, { ours: true, tag: 'default' }],
            ['Few-shot prompt †', 97.1, 99.7, null, null],
            ['Technical documentation instead', 66.0, 78.7, 41.6, 60.6, { sep: true }]
          ],
          TEP: [
            ['No tool-usage guidance', 69.0, 79.7, null, null],
            ['Zero-shot prompt', 70.3, 81.0, 50.5, 69.7, { ours: true, tag: 'default' }],
            ['Few-shot prompt †', 77.2, 86.9, null, null],
            ['Technical documentation instead', 49.5, 68.7, 26.7, 46.4, { sep: true }]
          ]
        }
      },
      {
        id: 'models',
        label: 'Language model',
        first: 'LLM backbone',
        note: 'Same tools and prompts, hypothesis-table protocol. AgentRCA works across different LLM backbones.',
        datasets: {
          PRONTO: [
            ['DeepSeek-V4.1-Flash', 90.8, 98.7, { ours: true, ref: 'deepseek' }],
            ['GPT-5.6 Luna', 88.3, 90.5, { ref: 'gpt56' }],
            ['GPT-5.6 Terra', 82.2, 87.0, { ref: 'gpt56' }],
            ['Qwen3-30B-A3B-Thinking', 78.4, 86.7, { ref: 'qwen' }],
            ['LLM without tools (raw data)', 28.3, null, { sep: true, ref: 'llmtime' }]
          ],
          TEP: [
            ['DeepSeek-V4.1-Flash', 70.3, 81.0, { ours: true, ref: 'deepseek' }],
            ['GPT-5.6 Luna', 70.0, 82.8, { ref: 'gpt56' }],
            ['GPT-5.6 Terra', 74.9, 85.9, { ref: 'gpt56' }],
            ['Qwen3-30B-A3B-Thinking', 50.5, 69.7, { ref: 'qwen' }],
            ['LLM without tools (raw data)', 33.8, null, { sep: true, ref: 'llmtime' }]
          ]
        }
      },
      {
        id: 'evidence',
        label: 'Evidence sources',
        first: 'Configuration',
        note: 'One evidence source removed at a time (DeepSeek-V4.1-Flash {deepseek}). Without regime matching, the statistical and correlation tools compare against a single normal reference pooled over all setpoints; TEP already uses a single reference, so its temporal-signature tool is removed instead.',
        datasets: {
          PRONTO: [
            ['Full AgentRCA', 90.8, 98.7, { ours: true }],
            ['No regime matching', 41.0, 72.1],
            ['No autoencoder residuals', 89.5, 98.7],
            ['No statistical shifts', 56.5, 86.7]
          ],
          TEP: [
            ['Full AgentRCA', 70.3, 81.0, { ours: true }],
            ['No temporal signatures', 64.6, 85.1],
            ['No autoencoder residuals', 64.4, 75.9],
            ['No statistical shifts', 68.2, 83.8]
          ]
        }
      }
    ]
  };

  /* One tabbed table widget per [data-tables] container. */
  function mountTables(container, tasks) {
    var state = { task: 0, dataset: {} };
    var taskTabs = el('div', { class: 'tabs', role: 'tablist', 'aria-label': 'Ablation' });
    var dsTabs = el('div', { class: 'seg', role: 'tablist', 'aria-label': 'Dataset' });
    var wrap = el('div', { class: 'table-wrap' });
    var table = el('table', { class: 'results' });
    var note = el('p', { class: 'table-note' });
    wrap.appendChild(table);
    container.appendChild(taskTabs);
    container.appendChild(dsTabs);
    container.appendChild(wrap);
    container.appendChild(note);

    function renderTabs(host, items, isOn, onPick) {
      host.innerHTML = '';
      items.forEach(function (label, i) {
        var b = el('button', { role: 'tab', 'aria-selected': String(isOn(i, label)), type: 'button' }, label);
        b.addEventListener('click', function () { onPick(i, label); render(); });
        host.appendChild(b);
      });
    }

    function headCell(text, short) {
      var th = el('th', { scope: 'col' });
      th.appendChild(el('span', { class: 'long' }, text));
      th.appendChild(el('span', { class: 'short', 'aria-hidden': 'true' }, short || text));
      return th;
    }

    function renderTable(task) {
      var rows = task.datasets[state.dataset[task.id]];
      var groups = task.groups || [null];
      var nCols = groups.length * 2;

      table.innerHTML = '';
      var thead = el('thead');
      if (task.groups) {
        var gr = el('tr', { class: 'group' });
        gr.appendChild(el('th'));
        groups.forEach(function (g) {
          var th = el('th', { colspan: '2', scope: 'colgroup' });
          th.appendChild(el('span', null, g));
          gr.appendChild(th);
        });
        thead.appendChild(gr);
      }
      var hr = el('tr');
      hr.appendChild(el('th', { scope: 'col' }, task.first));
      groups.forEach(function () {
        hr.appendChild(headCell('Top-1 (%) ↑', 'Top-1'));
        hr.appendChild(headCell('Top-2 (%) ↑', 'Top-2'));
      });
      thead.appendChild(hr);
      table.appendChild(thead);

      // best value per column (ties all marked)
      var best = [];
      for (var b = 0; b < nCols; b++) {
        best[b] = Math.max.apply(null, rows.map(function (r) { return typeof r[1 + b] === 'number' ? r[1 + b] : -Infinity; }));
      }

      var tbody = el('tbody');
      rows.forEach(function (row) {
        var opt = (typeof row[row.length - 1] === 'object' && row[row.length - 1] !== null) ? row[row.length - 1] : {};
        var cls = [opt.ours ? 'ours' : '', opt.sep ? 'sep' : ''].join(' ').trim();
        var tr = el('tr', cls ? { class: cls } : null);
        var name = el('td');
        if (row[0].indexOf('AgentRCA') !== -1) {
          var i = row[0].indexOf('AgentRCA');
          name.appendChild(document.createTextNode(row[0].slice(0, i)));
          name.appendChild(el('span', { class: 'ar' }, 'AgentRCA'));
          name.appendChild(document.createTextNode(row[0].slice(i + 8)));
        } else {
          name.textContent = row[0];
        }
        if (opt.ref) name.appendChild(cite(opt.ref));
        if (opt.ref === 'llmtime') name.appendChild(cite('sigllm'));
        if (opt.tag) name.appendChild(el('span', { class: 'tag' }, opt.tag));
        tr.appendChild(name);
        for (var c = 0; c < nCols; c++) {
          var v = row[1 + c];
          if (v == null) { tr.appendChild(el('td', { class: 'na' }, '–')); continue; }
          var tdCls = [c % 2 ? 't2' : '', v === best[c] ? 'best' : ''].join(' ').trim();
          var td = el('td', tdCls ? { class: tdCls } : null, v.toFixed(1));
          var bar = el('span', { class: 'bar', 'aria-hidden': 'true' });
          var fill = el('i');
          fill.style.width = v.toFixed(1) + '%';
          bar.appendChild(fill);
          td.appendChild(bar);
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
      note.textContent = '';
      appendRich(note, task.note + ' Bold: best in each column.');
    }

    function render() {
      var task = tasks[state.task];
      if (!state.dataset[task.id]) state.dataset[task.id] = Object.keys(task.datasets)[0];
      renderTabs(taskTabs, tasks.map(function (t) { return t.label; }),
        function (i) { return i === state.task; },
        function (i) {
          // keep the same dataset when switching ablation
          var cur = state.dataset[tasks[state.task].id];
          state.task = i;
          if (cur && tasks[i].datasets[cur]) state.dataset[tasks[i].id] = cur;
        });
      renderTabs(dsTabs, Object.keys(task.datasets),
        function (i, name) { return name === state.dataset[task.id]; },
        function (i, name) { state.dataset[task.id] = name; });
      renderTable(task);
    }
    render();
  }

  document.querySelectorAll('[data-tables]').forEach(function (c) {
    mountTables(c, TABLES[c.dataset.tables]);
  });

  /* ---------- Diagnostic trace replay ----------
     Steps appear one after another the first time a trace scrolls into view, and again on "Replay".
     The agent's own text (reasoning steps and the ranked diagnosis) is typed character by character;
     tool outputs arrive at once. Untyped text stays in the page, transparent, so the box keeps its final
     size (no layout shift) and screen readers get the full text.
     With reduced motion (or no IntersectionObserver), every step is shown at once. */
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var CPS = 60;          // typing speed, characters per second
  var traces = [];
  document.querySelectorAll('ol.trace').forEach(function (ol) {
    var t = { ol: ol, items: Array.prototype.slice.call(ol.children), timers: [], raf: 0, played: false };
    traces.push(t);
    var btn = ol.parentNode.querySelector('[data-replay]');
    if (reduce || !('IntersectionObserver' in window)) { if (btn) btn.hidden = true; return; }
    ol.classList.add('armed');
    if (btn) btn.addEventListener('click', function () { play(t); });
  });

  function typable(box) { return box.classList.contains('think') || box.classList.contains('diag'); }

  // Split every text node of the box (outside the label and the verdict) into typed text + transparent rest.
  function prepare(box) {
    if (box._tw) return box._tw;
    var parts = [];
    var walker = document.createTreeWalker(box, NodeFilter.SHOW_TEXT, {
      acceptNode: function (n) {
        if (!n.data.trim() || n.parentNode.closest('.who, .verdict')) return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_ACCEPT;
      }
    });
    var nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    nodes.forEach(function (node) {
      var full = node.data.replace(/\s+/g, ' ');  // same rendering (white-space: normal), no pauses on indentation
      var rest = el('span', { class: 'tw-rest' });
      node.parentNode.insertBefore(rest, node.nextSibling);
      parts.push({ node: node, rest: rest, full: full });
    });
    var caret = el('span', { class: 'tw-caret', 'aria-hidden': 'true' });
    box._tw = { parts: parts, caret: caret, total: parts.reduce(function (a, p) { return a + p.full.length; }, 0) };
    box.classList.add('tw');
    return box._tw;
  }
  function render(box, n, caret) {  // show the first n characters (caret: show the typing caret)
    var tw = prepare(box), left = n, caretAt = null;
    tw.parts.forEach(function (p) {
      var k = Math.max(0, Math.min(p.full.length, left));
      left -= p.full.length;
      p.node.data = p.full.slice(0, k);
      p.rest.textContent = p.full.slice(k);
      if (caretAt === null && k < p.full.length) caretAt = p;
    });
    if (caret && caretAt) caretAt.rest.parentNode.insertBefore(tw.caret, caretAt.rest);
    else if (tw.caret.parentNode) tw.caret.parentNode.removeChild(tw.caret);
    box.classList.toggle('typed', n >= tw.total);
  }
  function typeBox(t, box, done) {
    var total = prepare(box).total, t0 = null;
    function frame(now) {
      if (t0 === null) t0 = now;
      var n = Math.floor((now - t0) / 1000 * CPS);
      render(box, n, true);
      if (n >= total) { t.raf = 0; done(); } else t.raf = requestAnimationFrame(frame);
    }
    t.raf = requestAnimationFrame(frame);
  }
  function stop(t) {
    t.timers.forEach(clearTimeout); t.timers = [];
    if (t.raf) cancelAnimationFrame(t.raf); t.raf = 0;
    t.run = (t.run || 0) + 1;
  }
  function play(t) {
    stop(t);
    t.played = true;
    var run = t.run;
    t.items.forEach(function (li) {
      li.classList.remove('on');
      var box = li.querySelector('.tb');
      if (typable(box)) render(box, 0);
    });
    var i = 0;
    function next() {
      if (run !== t.run || i >= t.items.length) return;
      var li = t.items[i++], box = li.querySelector('.tb');
      li.classList.add('on');
      if (typable(box)) {
        typeBox(t, box, function () { t.timers.push(setTimeout(next, 350)); });
      } else {
        t.timers.push(setTimeout(next, 900));  // a tool output arrives in one piece
      }
    }
    t.timers.push(setTimeout(next, 150));
  }
  function showAll(t) {
    stop(t);
    t.items.forEach(function (li) {
      li.classList.add('on');
      var box = li.querySelector('.tb');
      if (box._tw) render(box, box._tw.total);
    });
  }
  if (!reduce && 'IntersectionObserver' in window) {
    var tio = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        var t = traces.filter(function (x) { return x.ol === e.target; })[0];
        if (e.isIntersecting && !t.played) play(t);
      });
    }, { threshold: 0.25 });
    traces.forEach(function (t) { tio.observe(t.ol); });
  }

  /* ---------- Tab groups (benchmarks, traces) ---------- */
  document.querySelectorAll('[data-tabgroup]').forEach(function (group) {
    var btns = group.querySelectorAll('button[data-target]');
    btns.forEach(function (btn) {
      btn.addEventListener('click', function () {
        btns.forEach(function (b) {
          var on = b === btn;
          b.setAttribute('aria-selected', String(on));
          document.getElementById(b.dataset.target).hidden = !on;
        });
        // a newly shown trace plays from the start; one hidden mid-play is completed
        traces.forEach(function (t) {
          var panel = t.ol.closest('.panel');
          if (!panel || !t.ol.classList.contains('armed')) return;
          if (panel.id === btn.dataset.target) play(t); else showAll(t);
        });
      });
    });
  });

  /* ---------- Phones: auto-hiding nav and back-to-top button ---------- */
  var nav = document.querySelector('.nav');
  var toTop = document.getElementById('toTop');
  var phone = window.matchMedia('(max-width: 759px)');
  var navOff = 0, lastY = Math.max(0, window.scrollY), ticking = false, snapTimer;
  function setNavOff(v, snap) {
    navOff = v;
    nav.classList.toggle('nav-snap', !!snap);
    nav.style.transform = v ? 'translateY(' + (-v) + 'px)' : '';
  }
  function onScroll() {
    ticking = false;
    var y = Math.max(0, window.scrollY);
    var dy = y - lastY;
    lastY = y;
    var show = y > window.innerHeight * 0.8;
    toTop.classList.toggle('show', show);
    toTop.tabIndex = show ? 0 : -1;
    if (!phone.matches) { if (navOff) setNavOff(0); return; }
    var h = nav.offsetHeight;
    var next = Math.min(h, Math.max(0, navOff + dy));
    if (y < h) next = Math.min(next, y);  // always fully shown at the very top
    if (next !== navOff) setNavOff(next, false);
    clearTimeout(snapTimer);
    snapTimer = setTimeout(function () {
      if (navOff > 0 && navOff < h) setNavOff(navOff > h / 2 && window.scrollY > h ? h : 0, true);
    }, 150);
  }
  window.addEventListener('scroll', function () {
    if (!ticking) { ticking = true; requestAnimationFrame(onScroll); }
  }, { passive: true });
  phone.addEventListener('change', onScroll);
  toTop.addEventListener('click', function () {
    window.scrollTo(0, 0);  // smooth via CSS scroll-behavior, instant with reduced motion
    if (location.hash) history.replaceState(null, '', location.pathname + location.search);
  });
  onScroll();

  /* ---------- References: collapsible on phones, always open on wider screens ---------- */
  var refsBox = document.getElementById('refsBox');
  var wide = window.matchMedia('(min-width: 760px)');
  function syncRefs() { if (wide.matches) refsBox.open = true; }
  refsBox.open = wide.matches || location.hash.indexOf('#ref-') === 0;
  wide.addEventListener('change', syncRefs);
  refsBox.querySelector('summary').addEventListener('click', function (e) {
    if (wide.matches) e.preventDefault();
  });
  document.addEventListener('click', function (e) {
    if (e.target.closest && e.target.closest('a[href^="#ref-"]')) refsBox.open = true;
  }, true);
  window.addEventListener('hashchange', function () {
    if (location.hash.indexOf('#ref-') === 0) refsBox.open = true;
  });

  /* ---------- BibTeX copy ---------- */
  var copyBtn = document.getElementById('copyBib');
  copyBtn.addEventListener('click', function () {
    var text = document.getElementById('bib').textContent;
    var label = copyBtn.querySelector('span');
    function done(ok) {
      label.textContent = ok ? 'Copied' : 'Press ⌘C';
      setTimeout(function () { label.textContent = 'Copy'; }, 1600);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () { done(true); }, function () { done(false); });
    } else {
      done(false);
    }
  });
})();

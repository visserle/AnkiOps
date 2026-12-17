(function () {
    var blocks = document.querySelectorAll("pre > code.language-mermaid");
    if (!blocks.length) return;

    var nightModeSelector = ".nightMode, .night_mode, .night-mode";

    function isNightMode() {
        return document.querySelector(nightModeSelector) !== null;
    }

    function nextRenderId() {
        window.ankiOpsMermaidRenderCountV13 =
            (window.ankiOpsMermaidRenderCountV13 || 0) + 1;
        return (
            "ankiops-mermaid-" +
            Date.now() +
            "-" +
            window.ankiOpsMermaidRenderCountV13
        );
    }

    function styleWrapper(wrapper) {
        wrapper.style.fontWeight = "normal";
        wrapper.style.maxWidth = "100%";
        wrapper.style.overflowX = "auto";
        var svg = wrapper.firstElementChild;
        if (svg) {
            svg.style.maxWidth = "100%";
            svg.style.height = "auto";
        }
    }

    function renderDiagram(mermaid, wrapper, source, onRendered) {
        var darkMode = isNightMode();
        var renderRequest = (wrapper.ankiOpsMermaidRenderRequest || 0) + 1;
        wrapper.ankiOpsMermaidRenderRequest = renderRequest;
        var renderOptions = {
            config: {
                theme: darkMode ? "redux-dark-color" : "redux-color",
                themeVariables: { darkMode: darkMode }
            }
        };

        mermaid.render(nextRenderId(), source, renderOptions).then(function (result) {
            if (wrapper.ankiOpsMermaidRenderRequest !== renderRequest) return;
            if (darkMode !== isNightMode()) {
                renderDiagram(mermaid, wrapper, source, onRendered);
                return;
            }
            wrapper.innerHTML = result.svg;
            styleWrapper(wrapper);
            if (onRendered) onRendered();
        }).catch(function (error) {
            console.warn("AnkiOps could not render a Mermaid diagram.", error);
        });
    }

    function observeNightMode(mermaid) {
        if (window.ankiOpsMermaidThemeObserverV13 || !window.MutationObserver) return;
        var previousNightMode = isNightMode();
        var observer = new window.MutationObserver(function () {
            var nightMode = isNightMode();
            if (nightMode === previousNightMode) return;
            previousNightMode = nightMode;
            var diagrams = document.querySelectorAll(
                ".ankiops-mermaid[data-ankiops-mermaid-source]"
            );
            Array.prototype.forEach.call(diagrams, function (wrapper) {
                renderDiagram(
                    mermaid,
                    wrapper,
                    wrapper.getAttribute("data-ankiops-mermaid-source")
                );
            });
        });
        observer.observe(document.documentElement, {
            attributes: true,
            attributeFilter: ["class"],
            subtree: true
        });
        window.ankiOpsMermaidThemeObserverV13 = observer;
    }

    var loadMermaid = window.ankiOpsMermaidLoadV13;
    if (!loadMermaid) {
        loadMermaid = new Promise(function (resolve, reject) {
            var script = document.createElement("script");
            script.src = "_ankiops_mermaid_13_0_0.js";
            script.onload = function () {
                resolve(window.mermaid);
            };
            script.onerror = reject;
            document.head.appendChild(script);
        });
        window.ankiOpsMermaidLoadV13 = loadMermaid;
    }

    loadMermaid.then(function (mermaid) {
        if (!mermaid) return;
        // Mermaid v13 freezes the global config after initialize(); keep the
        // Anki-specific light/dark theme on each render instead.
        if (!window.ankiOpsMermaidInitializedV13) {
            mermaid.initialize({ startOnLoad: false, securityLevel: "strict" });
            window.ankiOpsMermaidInitializedV13 = true;
        }
        observeNightMode(mermaid);

        Array.prototype.forEach.call(blocks, function (block) {
            if (block.getAttribute("data-ankiops-rendering")) return;
            block.setAttribute("data-ankiops-rendering", "true");
            var container = block.parentNode;
            var wrapper = document.createElement("div");
            wrapper.className = "ankiops-mermaid";
            wrapper.setAttribute("data-ankiops-mermaid-source", block.textContent);
            styleWrapper(wrapper);
            renderDiagram(mermaid, wrapper, block.textContent, function () {
                if (container && container.parentNode) {
                    container.replaceWith(wrapper);
                }
            });
        });
    }).catch(function (error) {
        console.warn("AnkiOps could not load its Mermaid renderer.", error);
    });
})();

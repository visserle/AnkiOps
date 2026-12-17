(function () {
    var currentScript = document.currentScript;
    if (!currentScript) {
        var clozeScripts = document.querySelectorAll(
            "script[data-ankiops-cloze-side]"
        );
        currentScript = clozeScripts[clozeScripts.length - 1] || null;
    }
    var clozeSide = currentScript && currentScript.getAttribute(
        "data-ankiops-cloze-side"
    );
    var isClozeFront = clozeSide === "front";
    var hideInactiveClozes = currentScript && currentScript.getAttribute(
        "data-ankiops-cloze-mode"
    ) === "hide-all";
    var clozeSourceTemplate = clozeSide && (
        document.getElementById("ankiops-mermaid-cloze-source") ||
        (hideInactiveClozes && document.getElementById("hidden_raw"))
    );
    var clozeSourceContent = clozeSourceTemplate && (
        clozeSourceTemplate.content || clozeSourceTemplate
    );
    var clozeRenderer = window.ankiOpsMermaidClozeV13;
    var blockSelector = hideInactiveClozes
        ? "#content_display pre > code.language-mermaid"
        : "pre > code.language-mermaid";
    var blocks = document.querySelectorAll(blockSelector);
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
        if (!svg) return;

        svg.style.width = "100%";
        svg.style.height = "auto";
        var label = svg.querySelector("text");
        var viewBox = svg.viewBox && svg.viewBox.baseVal;
        var cardFontSize = parseFloat(window.getComputedStyle(wrapper).fontSize);
        var diagramFontSize = label && parseFloat(
            window.getComputedStyle(label).fontSize
        );
        if (
            viewBox &&
            viewBox.width > 0 &&
            Number.isFinite(cardFontSize) &&
            Number.isFinite(diagramFontSize) &&
            diagramFontSize > 0
        ) {
            // Mermaid's SVG is sized to its own font. Cap its width at the
            // scale where diagram labels match surrounding card text. Since
            // the SVG remains width:100%, narrower cards still shrink it to fit.
            var targetWidth = viewBox.width * cardFontSize / diagramFontSize;
            svg.style.maxWidth = targetWidth.toFixed(2) + "px";
        } else {
            svg.style.maxWidth = "100%";
        }
    }

    function renderDiagram(
        mermaid,
        wrapper,
        source,
        clozes,
        isFront,
        hideInactive,
        onRendered
    ) {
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
                renderDiagram(
                    mermaid,
                    wrapper,
                    source,
                    clozes,
                    isFront,
                    hideInactive,
                    onRendered
                );
                return;
            }
            wrapper.innerHTML = result.svg;
            if (onRendered) onRendered();
            styleWrapper(wrapper);
            if (clozeRenderer) {
                clozeRenderer.restoreClozeMarkers(
                    wrapper,
                    clozes,
                    isFront,
                    hideInactive
                );
            }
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
                    wrapper.getAttribute("data-ankiops-mermaid-source"),
                    wrapper.ankiOpsMermaidClozes || [],
                    wrapper.ankiOpsMermaidClozeFront === true,
                    wrapper.ankiOpsMermaidHideInactive === true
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

        var rawSources = [];
        var activeClozes = [];
        var rawFieldText = "";
        if (
            clozeRenderer &&
            clozeSourceContent &&
            clozeSourceContent.querySelectorAll
        ) {
            var rawBlocks = clozeSourceContent.querySelectorAll(
                "pre > code.language-mermaid"
            );
            Array.prototype.forEach.call(rawBlocks, function (block) {
                rawSources.push(block.textContent || "");
            });
            rawFieldText = clozeSourceContent.textContent || "";
            if (rawSources.length === blocks.length) {
                activeClozes = clozeRenderer.activeOrdinals(
                    rawSources,
                    blocks,
                    rawFieldText
                );
            }
        }

        Array.prototype.forEach.call(blocks, function (block, index) {
            if (block.getAttribute("data-ankiops-rendering")) return;
            block.setAttribute("data-ankiops-rendering", "true");
            var container = block.parentNode;
            var wrapper = document.createElement("div");
            wrapper.className = "ankiops-mermaid";

            var source = block.textContent || "";
            var clozes = [];
            if (
                clozeRenderer &&
                rawSources.length === blocks.length &&
                activeClozes.length
            ) {
                var prepared = clozeRenderer.prepareClozeSource(
                    rawSources[index],
                    activeClozes,
                    hideInactiveClozes
                );
                source = prepared.source;
                clozes = prepared.clozes;
            }

            wrapper.setAttribute("data-ankiops-mermaid-source", source);
            wrapper.ankiOpsMermaidClozes = clozes;
            wrapper.ankiOpsMermaidClozeFront = isClozeFront;
            wrapper.ankiOpsMermaidHideInactive = hideInactiveClozes;
            styleWrapper(wrapper);
            renderDiagram(
                mermaid,
                wrapper,
                source,
                clozes,
                isClozeFront,
                hideInactiveClozes,
                function () {
                    if (container && container.parentNode) {
                        container.replaceWith(wrapper);
                    }
                }
            );
        });
    }).catch(function (error) {
        console.warn("AnkiOps could not load its Mermaid renderer.", error);
    });
})();

(function () {
    var blocks = document.querySelectorAll("pre > code.language-mermaid");
    if (!blocks.length) return;

    var loadMermaid = window.ankiOpsMermaidLoad;
    if (!loadMermaid) {
        loadMermaid = new Promise(function (resolve, reject) {
            var script = document.createElement("script");
            script.src = "_ankiops_mermaid_12_4_1.js";
            script.onload = function () {
                resolve(window.mermaid);
            };
            script.onerror = reject;
            document.head.appendChild(script);
        });
        window.ankiOpsMermaidLoad = loadMermaid;
    }

    loadMermaid.then(function (mermaid) {
        if (!mermaid) return;
        mermaid.initialize({ startOnLoad: false, securityLevel: "strict" });
        Array.prototype.forEach.call(blocks, function (block, index) {
            if (block.getAttribute("data-ankiops-rendering")) return;
            block.setAttribute("data-ankiops-rendering", "true");
            var container = block.parentNode;
            var id = "ankiops-mermaid-" + Date.now() + "-" + index;
            mermaid.render(id, block.textContent).then(function (result) {
                var wrapper = document.createElement("div");
                wrapper.className = "ankiops-mermaid";
                wrapper.style.fontWeight = "normal";
                wrapper.style.maxWidth = "100%";
                wrapper.style.overflowX = "auto";
                wrapper.innerHTML = result.svg;
                var svg = wrapper.firstElementChild;
                if (svg) {
                    svg.style.maxWidth = "100%";
                    svg.style.height = "auto";
                }
                if (container && container.parentNode) {
                    container.replaceWith(wrapper);
                }
            }).catch(function (error) {
                console.warn("AnkiOps could not render a Mermaid diagram.", error);
            });
        });
    }).catch(function (error) {
        console.warn("AnkiOps could not load its Mermaid renderer.", error);
    });
})();

(function (root, factory) {
    var api = factory(root);
    if (typeof module !== "undefined" && module.exports) {
        module.exports = api;
    } else {
        root.ankiOpsMermaidClozeV13 = api;
    }
})(typeof window !== "undefined" ? window : globalThis, function (root) {
    var MARK_START = "\u2063";
    var MARK_ID_END = "\u2060";
    var MARK_ZERO = "\u2061";
    var MARK_ONE = "\u2062";
    var MARK_END = "\u2064";
    var MARKER_PATTERN = /\u2063([\u2061\u2062]+)\u2060|\u2064/g;
    var SVG_NS = "http://www.w3.org/2000/svg";

    // Parse native Anki cloze syntax and mark active answers before Mermaid
    // sees the source, so Mermaid measures the full answer on either side.
    function appendClozeText(parent, text) {
        if (!text) return;
        if (parent.cloze && parent.hint === null) {
            var hintIndex = text.indexOf("::");
            if (hintIndex !== -1) {
                parent.hint = text.slice(hintIndex + 2);
                text = text.slice(0, hintIndex);
            }
        }
        if (text) parent.children.push({ text: text });
    }

    function parseClozeSource(source) {
        var rootNode = { children: [] };
        var stack = [rootNode];
        var clozes = [];
        var token = /\{\{c(\d+(?:,\d+)*)::|\}\}/g;
        var lastIndex = 0;
        var match;

        while ((match = token.exec(source)) !== null) {
            appendClozeText(
                stack[stack.length - 1],
                source.slice(lastIndex, match.index)
            );
            lastIndex = token.lastIndex;

            if (match[1]) {
                var cloze = {
                    cloze: true,
                    ordinals: match[1].split(","),
                    children: [],
                    hint: null
                };
                stack[stack.length - 1].children.push(cloze);
                stack.push(cloze);
                clozes.push(cloze);
            } else if (stack.length > 1) {
                stack.pop();
            } else {
                appendClozeText(stack[0], match[0]);
            }
        }

        appendClozeText(
            stack[stack.length - 1],
            source.slice(lastIndex)
        );
        return { nodes: rootNode.children, clozes: clozes };
    }

    function answerText(nodes) {
        return nodes.map(function (node) {
            return node.text !== undefined ? node.text : answerText(node.children);
        }).join("");
    }

    function markerStart(id) {
        var bits = id.toString(2).replace(/0/g, MARK_ZERO).replace(/1/g, MARK_ONE);
        return MARK_START + bits + MARK_ID_END;
    }

    function markerId(bits) {
        return parseInt(
            bits.replace(/\u2061/g, "0").replace(/\u2062/g, "1"),
            2
        );
    }

    function renderClozeNodes(nodes, activeOrdinals, clozes, hideInactive) {
        var output = "";
        nodes.forEach(function (node) {
            if (node.text !== undefined) {
                output += node.text;
                return;
            }

            var active = node.ordinals.some(function (ordinal) {
                return activeOrdinals[ordinal] === true;
            });
            if (active || hideInactive) {
                var id = clozes.length + 1;
                var answer = answerText(node.children);
                clozes.push({
                    id: id,
                    active: active,
                    answer: answer,
                    placeholder: active && node.hint
                        ? "[" + node.hint + "]"
                        : "[...]"
                });
                output += markerStart(id) + answer + MARK_END;
            } else {
                output += renderClozeNodes(
                    node.children,
                    activeOrdinals,
                    clozes,
                    hideInactive
                );
            }
        });
        return output;
    }

    function prepareClozeSource(source, activeOrdinals, hideInactive) {
        var parsed = parseClozeSource(source);
        var active = Object.create(null);
        (activeOrdinals || []).forEach(function (ordinal) {
            active[String(ordinal)] = true;
        });
        var clozes = [];
        return {
            source: renderClozeNodes(parsed.nodes, active, clozes, hideInactive),
            clozes: clozes
        };
    }

    function replaceMarkedText(source, clozes, isFront, hideInactive) {
        var output = "";
        var currentId = null;
        var lastIndex = 0;
        var match;
        MARKER_PATTERN.lastIndex = 0;

        while ((match = MARKER_PATTERN.exec(source)) !== null) {
            if (match[1] !== undefined) {
                output += source.slice(lastIndex, match.index);
                currentId = markerId(match[1]);
                lastIndex = MARKER_PATTERN.lastIndex;
            } else if (currentId !== null) {
                var text = source.slice(lastIndex, match.index);
                var cloze = clozes[currentId - 1];
                output += cloze && (isFront || (hideInactive && !cloze.active))
                    ? cloze.placeholder
                    : text;
                currentId = null;
                lastIndex = MARKER_PATTERN.lastIndex;
            } else {
                output += source.slice(lastIndex, MARKER_PATTERN.lastIndex);
                lastIndex = MARKER_PATTERN.lastIndex;
            }
        }

        if (currentId !== null) {
            var remaining = source.slice(lastIndex);
            var openCloze = clozes[currentId - 1];
            output += openCloze && (
                isFront || (hideInactive && !openCloze.active)
            )
                ? openCloze.placeholder
                : remaining;
        } else {
            output += source.slice(lastIndex);
        }
        return output;
    }

    // Determine the active cloze ordinals from Anki's rendered field. The
    // source-order fallbacks cover clients that omit data-ordinal.
    function hasClass(element, name) {
        return !!(element.classList && element.classList.contains(name));
    }

    function addOrdinals(target, value) {
        String(value || "").split(",").forEach(function (ordinal) {
            ordinal = ordinal.trim();
            if (/^\d+$/.test(ordinal) && Number(ordinal) > 0) {
                target[ordinal] = true;
            }
        });
    }

    function activeOrdinals(rawSources, visibleBlocks, rawFieldText, doc) {
        var active = Object.create(null);
        var markedElements = doc.querySelectorAll(".cloze[data-ordinal]");
        Array.prototype.forEach.call(markedElements, function (element) {
            if (!hasClass(element, "cloze-inactive")) {
                addOrdinals(active, element.getAttribute("data-ordinal"));
            }
        });
        if (Object.keys(active).length) return Object.keys(active);

        // Older Anki renderers may omit data-ordinal. Pair the native
        // active/inactive spans with the source clozes in field order.
        var renderedClozes = doc.querySelectorAll(".cloze, .cloze-inactive");
        var parsedField = parseClozeSource(rawFieldText);
        if (renderedClozes.length === parsedField.clozes.length) {
            Array.prototype.forEach.call(renderedClozes, function (element, index) {
                if (
                    hasClass(element, "cloze") &&
                    !hasClass(element, "cloze-inactive")
                ) {
                    parsedField.clozes[index].ordinals.forEach(function (ordinal) {
                        active[ordinal] = true;
                    });
                }
            });
            if (Object.keys(active).length) return Object.keys(active);
        }

        // Last-resort local pairing handles clients that emit cloze spans only
        // inside Mermaid code blocks.
        rawSources.forEach(function (source, index) {
            var parsed = parseClozeSource(source);
            var elements = visibleBlocks[index].querySelectorAll(
                ".cloze, .cloze-inactive"
            );
            if (elements.length !== parsed.clozes.length) return;
            Array.prototype.forEach.call(elements, function (element, clozeIndex) {
                if (
                    hasClass(element, "cloze") &&
                    !hasClass(element, "cloze-inactive")
                ) {
                    parsed.clozes[clozeIndex].ordinals.forEach(function (ordinal) {
                        active[ordinal] = true;
                    });
                }
            });
        });
        return Object.keys(active);
    }

    // Restore cloze markers in Mermaid's SVG (or HTML foreignObject) labels.
    function svgTextElement(element, doc) {
        while (element && element !== doc) {
            if (
                element.namespaceURI === SVG_NS &&
                element.localName === "text"
            ) {
                return element;
            }
            element = element.parentNode;
        }
        return null;
    }

    function makeSvgCloze(doc, text, width) {
        var element = doc.createElementNS(SVG_NS, "tspan");
        element.setAttribute("class", "cloze");
        element.setAttribute("fill", "currentColor");
        element.textContent = text;
        if (Number.isFinite(width) && width > 0) {
            element.setAttribute("textLength", width.toFixed(2));
            element.setAttribute("lengthAdjust", "spacingAndGlyphs");
        }
        return element;
    }

    function makeHtmlCloze(doc, text, cloze, isFront) {
        if (!isFront) {
            var answer = doc.createElement("span");
            answer.className = "cloze";
            answer.textContent = text;
            return answer;
        }

        // Keep the hidden answer in flow to retain its measured width, and
        // overlay the prompt without affecting Mermaid's label geometry.
        var slot = doc.createElement("span");
        slot.style.position = "relative";
        slot.style.display = "inline-block";
        var hiddenAnswer = doc.createElement("span");
        hiddenAnswer.style.visibility = "hidden";
        hiddenAnswer.style.whiteSpace = "pre";
        hiddenAnswer.textContent = text;
        var prompt = doc.createElement("span");
        prompt.className = "cloze";
        prompt.style.position = "absolute";
        prompt.style.left = "50%";
        prompt.style.top = "0";
        prompt.style.transform = "translateX(-50%)";
        prompt.style.whiteSpace = "nowrap";
        prompt.textContent = cloze.placeholder;
        slot.appendChild(hiddenAnswer);
        slot.appendChild(prompt);
        return slot;
    }

    function makeInactiveCloze(doc, text, answer, showPrompt, isSvg) {
        var element;
        if (isSvg) {
            element = makeSvgCloze(doc, text, 0);
        } else {
            element = doc.createElement("span");
            element.textContent = text;
        }
        element.setAttribute("class", "ankiops-mermaid-inactive-cloze");
        element.ankiOpsMermaidAnswerSegment = answer;
        element.ankiOpsMermaidShowPrompt = showPrompt;
        return element;
    }

    function scanMarkedText(text, currentId) {
        var parts = [];
        var lastIndex = 0;
        var match;
        MARKER_PATTERN.lastIndex = 0;
        while ((match = MARKER_PATTERN.exec(text)) !== null) {
            if (match.index > lastIndex) {
                parts.push({
                    text: text.slice(lastIndex, match.index),
                    markerId: currentId,
                    start: lastIndex
                });
            }
            currentId = match[1] !== undefined ? markerId(match[1]) : null;
            lastIndex = MARKER_PATTERN.lastIndex;
        }
        if (lastIndex < text.length) {
            parts.push({
                text: text.slice(lastIndex),
                markerId: currentId,
                start: lastIndex
            });
        }
        return { parts: parts, currentId: currentId };
    }

    function measureSvgText(textElement, start, length) {
        if (!length || !textElement.getSubStringLength) return 0;
        try {
            return textElement.getSubStringLength(start, length);
        } catch (_error) {
            return 0;
        }
    }

    function restoreTextContainer(
        container,
        records,
        isFront,
        hideInactive,
        showAll,
        shown,
        doc
    ) {
        var showText = root.NodeFilter ? root.NodeFilter.SHOW_TEXT : 4;
        var walker = doc.createTreeWalker(container, showText, null, false);
        var textNodes = [];
        while (walker.nextNode()) textNodes.push(walker.currentNode);

        var textElement = svgTextElement(container, doc);
        var currentId = null;
        var globalOffset = 0;
        var preparedNodes = textNodes.map(function (node) {
            var value = node.nodeValue || "";
            var scan = scanMarkedText(value, currentId);
            currentId = scan.currentId;
            var parts = scan.parts.map(function (part) {
                var width = 0;
                var showPrompt = false;
                var cloze = part.markerId && records[part.markerId - 1];
                if (cloze && textElement) {
                    width = measureSvgText(
                        textElement,
                        globalOffset + part.start,
                        part.text.length
                    );
                }
                if (isFront && cloze && cloze.active && !shown[part.markerId]) {
                    showPrompt = true;
                    shown[part.markerId] = true;
                } else if (
                    hideInactive &&
                    cloze &&
                    !cloze.active &&
                    !shown["inactive-" + part.markerId]
                ) {
                    showPrompt = true;
                    shown["inactive-" + part.markerId] = true;
                }
                return {
                    text: part.text,
                    markerId: part.markerId,
                    width: width,
                    showPrompt: showPrompt
                };
            });
            globalOffset += value.length;
            return { node: node, parts: parts };
        });

        preparedNodes.forEach(function (prepared) {
            var fragment = doc.createDocumentFragment();
            prepared.parts.forEach(function (part) {
                if (part.markerId === null) {
                    fragment.appendChild(doc.createTextNode(part.text));
                    return;
                }
                var cloze = records[part.markerId - 1];
                if (!cloze) {
                    fragment.appendChild(doc.createTextNode(part.text));
                    return;
                }
                if (hideInactive && !cloze.active) {
                    var hiddenText = showAll
                        ? part.text
                        : part.showPrompt
                          ? cloze.placeholder
                          : "";
                    fragment.appendChild(
                        makeInactiveCloze(
                            doc,
                            hiddenText,
                            part.text,
                            part.showPrompt,
                            !!textElement
                        )
                    );
                } else if (textElement) {
                    if (isFront) {
                        if (part.showPrompt) {
                            // The prompt inherits Mermaid's label font size.
                            // Do not stretch it to the answer width; Mermaid's
                            // text anchor centers a standalone cloze label.
                            fragment.appendChild(
                                makeSvgCloze(doc, cloze.placeholder, 0)
                            );
                        }
                    } else {
                        // Preserve the answer's advance if cloze styling (such
                        // as bold weight) changes its glyph width.
                        fragment.appendChild(makeSvgCloze(doc, part.text, part.width));
                    }
                } else if (isFront) {
                    if (part.showPrompt) {
                        fragment.appendChild(makeHtmlCloze(doc, part.text, cloze, true));
                    }
                } else {
                    fragment.appendChild(makeHtmlCloze(doc, part.text, cloze, false));
                }
            });
            if (prepared.node.parentNode) {
                prepared.node.parentNode.replaceChild(fragment, prepared.node);
            }
        });
    }

    function restoreClozeMarkers(wrapper, clozes, isFront, hideInactive) {
        if (!clozes || !clozes.length || !root.document) return;
        var doc = root.document;
        var svg = wrapper.querySelector("svg");
        if (!svg) return;
        var toggle = hideInactive && doc.getElementById("cloze_toggle");
        var showAll = !!(toggle && toggle.getAttribute("data-state") === "shown");
        var shown = Object.create(null);
        Array.prototype.forEach.call(svg.querySelectorAll("text"), function (element) {
            restoreTextContainer(
                element,
                clozes,
                isFront,
                hideInactive,
                showAll,
                shown,
                doc
            );
        });
        Array.prototype.forEach.call(
            svg.querySelectorAll("foreignObject"),
            function (element) {
                restoreTextContainer(
                    element,
                    clozes,
                    isFront,
                    hideInactive,
                    showAll,
                    shown,
                    doc
                );
            }
        );

        // Also sanitize SVG titles and accessible attributes so answers do not
        // leak through text that is not part of the visible label.
        var walker = doc.createTreeWalker(
            svg,
            root.NodeFilter ? root.NodeFilter.SHOW_TEXT : 4,
            null,
            false
        );
        var remainingTextNodes = [];
        while (walker.nextNode()) {
            if (MARKER_PATTERN.test(walker.currentNode.nodeValue || "")) {
                remainingTextNodes.push(walker.currentNode);
            }
            MARKER_PATTERN.lastIndex = 0;
        }
        remainingTextNodes.forEach(function (node) {
            node.nodeValue = replaceMarkedText(
                node.nodeValue || "",
                clozes,
                isFront,
                hideInactive
            );
        });
        Array.prototype.forEach.call(svg.querySelectorAll("*"), function (element) {
            Array.prototype.slice.call(element.attributes).forEach(function (attribute) {
                if (MARKER_PATTERN.test(attribute.value)) {
                    element.setAttribute(
                        attribute.name,
                        replaceMarkedText(
                            attribute.value,
                            clozes,
                            isFront,
                            hideInactive
                        )
                    );
                }
                MARKER_PATTERN.lastIndex = 0;
            });
        });
    }

    return {
        activeOrdinals: function (rawSources, visibleBlocks, rawFieldText) {
            return activeOrdinals(
                rawSources,
                visibleBlocks,
                rawFieldText,
                root.document
            );
        },
        parseClozeSource: parseClozeSource,
        prepareClozeSource: prepareClozeSource,
        replaceMarkedText: replaceMarkedText,
        restoreClozeMarkers: restoreClozeMarkers
    };
});

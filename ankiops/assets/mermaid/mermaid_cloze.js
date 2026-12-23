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

        appendClozeText(stack[stack.length - 1], source.slice(lastIndex));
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

    // Mermaid lays out a placeholder-length filler, never the hidden answer.
    // It also avoids parsing [...] as shape syntax in unquoted labels.
    function placeholderFiller(placeholder) {
        return new Array(Math.max(placeholder.length, 1) + 1).join(".");
    }

    function renderClozeNodes(nodes, activeOrdinals, options, clozes) {
        var output = "";
        nodes.forEach(function (node) {
            if (node.text !== undefined) {
                output += node.text;
                return;
            }

            var active = node.ordinals.some(function (ordinal) {
                return activeOrdinals[ordinal] === true;
            });
            var hideInactive =
                options.hideInactive && !active && !options.showAll;
            var collapse = (options.isFront && active) || hideInactive;

            if (collapse) {
                var placeholder =
                    options.isFront && active && node.hint
                        ? "[" + node.hint + "]"
                        : "[...]";
                var id = clozes.length + 1;
                clozes.push({
                    id: id,
                    display: placeholder,
                    placeholder: true,
                    className: active
                        ? "cloze"
                        : options.hideInactive
                          ? "inactive-cloze"
                          : null
                });
                output +=
                    markerStart(id) + placeholderFiller(placeholder) + MARK_END;
            } else if (active) {
                var answer = answerText(node.children);
                var answerId = clozes.length + 1;
                clozes.push({
                    id: answerId,
                    display: answer,
                    placeholder: false,
                    className: "cloze"
                });
                output += markerStart(answerId) + answer + MARK_END;
            } else {
                output += renderClozeNodes(
                    node.children,
                    activeOrdinals,
                    options,
                    clozes
                );
            }
        });
        return output;
    }

    function prepareClozeSource(source, activeOrdinals, options) {
        var parsed = parseClozeSource(source);
        var active = Object.create(null);
        (activeOrdinals || []).forEach(function (ordinal) {
            active[String(ordinal)] = true;
        });
        var clozes = [];
        options = options || {};
        return {
            source: renderClozeNodes(
                parsed.nodes,
                active,
                {
                    isFront: options.isFront === true,
                    hideInactive: options.hideInactive === true,
                    showAll: options.showAll === true
                },
                clozes
            ),
            clozes: clozes
        };
    }

    function replaceMarkedText(source, clozes) {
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
                output += cloze ? cloze.display : text;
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
            output += openCloze ? openCloze.display : remaining;
        } else {
            output += source.slice(lastIndex);
        }
        return output;
    }

    function hasClass(element, name) {
        return !!(element.classList && element.classList.contains(name));
    }

    function parseOrdinals(value) {
        var seen = Object.create(null);
        var ordinals = [];
        String(value || "").split(",").forEach(function (ordinal) {
            ordinal = ordinal.trim();
            if (/^\d+$/.test(ordinal) && Number(ordinal) > 0 && !seen[ordinal]) {
                seen[ordinal] = true;
                ordinals.push(ordinal);
            }
        });
        return ordinals;
    }

    function inferActiveOrdinals(ordinalLists) {
        var singleOrdinals = Object.create(null);
        var commonOrdinals = null;

        ordinalLists.forEach(function (values) {
            var ordinals = parseOrdinals(values.join(","));
            if (!ordinals.length) return;

            if (ordinals.length === 1) singleOrdinals[ordinals[0]] = true;
            commonOrdinals = commonOrdinals === null
                ? ordinals
                : commonOrdinals.filter(function (ordinal) {
                    return ordinals.indexOf(ordinal) !== -1;
                });
        });

        var singleMatches = Object.keys(singleOrdinals);
        if (singleMatches.length) return singleMatches;
        // A shared cloze's data-ordinal lists all its cards. If that's the only
        // evidence, any one common ordinal renders that shared cloze correctly.
        return commonOrdinals && commonOrdinals.length ? [commonOrdinals[0]] : [];
    }

    // Prefer Anki's active ordinal; source-order fallbacks cover clients that
    // omit data-ordinal from their rendered cloze spans.
    function activeOrdinals(rawSources, visibleBlocks, rawFieldText, doc) {
        if (!doc) return [];

        var activeOrdinalLists = [];
        var markedElements = doc.querySelectorAll(".cloze[data-ordinal]");
        Array.prototype.forEach.call(markedElements, function (element) {
            if (!hasClass(element, "cloze-inactive")) {
                activeOrdinalLists.push(
                    parseOrdinals(element.getAttribute("data-ordinal"))
                );
            }
        });
        var inferred = inferActiveOrdinals(activeOrdinalLists);
        if (inferred.length) return inferred;

        var renderedClozes = doc.querySelectorAll(".cloze, .cloze-inactive");
        var parsedField = parseClozeSource(rawFieldText);
        if (renderedClozes.length === parsedField.clozes.length) {
            activeOrdinalLists = [];
            Array.prototype.forEach.call(renderedClozes, function (element, index) {
                if (
                    hasClass(element, "cloze") &&
                    !hasClass(element, "cloze-inactive")
                ) {
                    activeOrdinalLists.push(parsedField.clozes[index].ordinals);
                }
            });
            inferred = inferActiveOrdinals(activeOrdinalLists);
            if (inferred.length) return inferred;
        }

        activeOrdinalLists = [];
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
                    activeOrdinalLists.push(parsed.clozes[clozeIndex].ordinals);
                }
            });
        });
        return inferActiveOrdinals(activeOrdinalLists);
    }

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

    function scanMarkedText(text, currentId) {
        var parts = [];
        var lastIndex = 0;
        var match;
        MARKER_PATTERN.lastIndex = 0;
        while ((match = MARKER_PATTERN.exec(text)) !== null) {
            if (match.index > lastIndex) {
                parts.push({
                    text: text.slice(lastIndex, match.index),
                    markerId: currentId
                });
            }
            if (match[1] !== undefined) {
                currentId = markerId(match[1]);
                lastIndex = MARKER_PATTERN.lastIndex;
            } else if (currentId !== null) {
                currentId = null;
                lastIndex = MARKER_PATTERN.lastIndex;
            } else {
                parts.push({
                    text: text.slice(match.index, MARKER_PATTERN.lastIndex),
                    markerId: null
                });
                lastIndex = MARKER_PATTERN.lastIndex;
            }
        }
        if (lastIndex < text.length) {
            parts.push({ text: text.slice(lastIndex), markerId: currentId });
        }
        return { parts: parts, currentId: currentId };
    }

    function makeClozeElement(doc, text, isSvg, className) {
        var element;
        className = className || "cloze";
        if (isSvg) {
            element = doc.createElementNS(SVG_NS, "tspan");
            element.setAttribute("class", className);
            if (className === "cloze") {
                // SVG text needs fill=currentColor for Anki's .cloze color to apply.
                element.setAttribute("fill", "currentColor");
            }
        } else {
            element = doc.createElement("span");
            element.className = className;
        }
        element.textContent = text;
        return element;
    }

    function restoreTextContainer(container, records, shown, doc) {
        var showText = root.NodeFilter ? root.NodeFilter.SHOW_TEXT : 4;
        var walker = doc.createTreeWalker(container, showText, null, false);
        var textNodes = [];
        while (walker.nextNode()) textNodes.push(walker.currentNode);

        var isSvg = !!svgTextElement(container, doc);
        var currentId = null;
        textNodes.forEach(function (node) {
            var scan = scanMarkedText(node.nodeValue || "", currentId);
            currentId = scan.currentId;
            var fragment = doc.createDocumentFragment();
            scan.parts.forEach(function (part) {
                if (part.markerId === null) {
                    fragment.appendChild(doc.createTextNode(part.text));
                    return;
                }

                var cloze = records[part.markerId - 1];
                if (!cloze) {
                    fragment.appendChild(doc.createTextNode(part.text));
                    return;
                }

                var text = part.text;
                if (cloze.placeholder) {
                    if (shown[part.markerId]) {
                        text = "";
                    } else {
                        text = cloze.display;
                        shown[part.markerId] = true;
                    }
                }
                if (!text) return;

                if (
                    cloze.className === "cloze" ||
                    cloze.className === "inactive-cloze"
                ) {
                    fragment.appendChild(
                        makeClozeElement(doc, text, isSvg, cloze.className)
                    );
                } else {
                    fragment.appendChild(doc.createTextNode(text));
                }
            });
            if (node.parentNode) node.parentNode.replaceChild(fragment, node);
        });
    }

    function restoreClozeMarkers(wrapper, clozes) {
        if (!clozes || !clozes.length || !root.document) return;
        var doc = root.document;
        var svg = wrapper.querySelector("svg");
        if (!svg) return;

        var shown = Object.create(null);
        Array.prototype.forEach.call(svg.querySelectorAll("text"), function (element) {
            restoreTextContainer(element, clozes, shown, doc);
        });
        Array.prototype.forEach.call(
            svg.querySelectorAll("foreignObject"),
            function (element) {
                restoreTextContainer(element, clozes, shown, doc);
            }
        );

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
            node.nodeValue = replaceMarkedText(node.nodeValue || "", clozes);
        });
        Array.prototype.forEach.call(svg.querySelectorAll("*"), function (element) {
            Array.prototype.slice.call(element.attributes).forEach(function (attribute) {
                if (MARKER_PATTERN.test(attribute.value)) {
                    element.setAttribute(
                        attribute.name,
                        replaceMarkedText(attribute.value, clozes)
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

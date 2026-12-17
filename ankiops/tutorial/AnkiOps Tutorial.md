Q: Welcome to AnkiOps!
A: Anki decks ↔ Markdown files, in perfect sync
E: Edit in your text editor, review in Anki.

![](sync_arrows.png){width=150}
M: Neat!

---

T: AnkiOps supports {{c1::cloze deletions}} and even {{c1::multiple}} {{c2::clozes}} in one card.

---

Q: What is this?
C1: A multiple choice question
C2: with
C3: automatically randomized answers.
A: 1,3
E: The order changes dynamically between each review.

---

Q: What Markdown features are supported?
A: **Bold text**, *italic text*, ==highlighted text==, ~~strikethrough~~, `inline code`,

> blockquotes,
> another one,

1. ordered lists,
   - even nested unordered items,

| Beautiful | Tables, |
| --- | --- |
| inline formula: | \(E = mc^2\), and |

\[\int_{-\infty}^{\infty} e^{-x^2} dx = \sqrt{\pi},\] and, of course, code blocks:

```python
def truth():
    print("AnkiOps is awesome")
```
E: *Everything renders beautifully on desktop and mobile.*

---

Q: From version 0.7 onward, AnkiOps also supports…
A: Mermaid diagrams.
E: For more examples, see the [Mermaid documentation](https://mermaid.ai/open-source/syntax/all-examples.html).

```mermaid
flowchart TD
    A[Christmas] -->|Get money| B(Go shopping)
    B --> C{Let me think}
    C -->|One| D[Laptop]
    C -->|Two| E[iPhone]
    C -->|Three| F[fa:fa-car Car]
```

---

Q: How do I get started?
A: Run `ankiops fa` to sync files --> Anki

Run `ankiops af` to sync Anki --> files
E: ==Note==: AnkiOps only acts on note types defined within the `note_types/` folder.


Check the README for detailed documentation!

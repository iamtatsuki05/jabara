---
title: Run your own codec in the demo
date: 2026-11-30T09:37:12Z
---

The demo says which device computed its result: the browser, the operating system, and the processor count that the browser reports ([#69](https://github.com/iamtatsuki05/jabara/pull/69), [#70](https://github.com/iamtatsuki05/jabara/pull/70)).

You can also write a codec in the page. The demo runs it in your browser beside the built-in codecs on the same checkpoint, and the library's own check decides whether it decodes bit for bit. Nothing is uploaded, and the code runs only when you press the button ([#68](https://github.com/iamtatsuki05/jabara/pull/68)).

document$.subscribe(() => {
  if (!window.katex) return
  for (const node of document.querySelectorAll(".arithmatex")) {
    // Remove the two-character delimiters supplied by Arithmatex.
    const tex = node.textContent.trim()
    if (!tex.startsWith("\\(") && !tex.startsWith("\\[")) continue
    katex.render(tex.slice(2, -2), node, {
      displayMode: tex.startsWith("\\["),
      throwOnError: false
    })
  }
})

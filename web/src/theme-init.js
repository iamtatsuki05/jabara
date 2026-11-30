// The theme switch. Base.astro inlines this file at the top of every page's head, as a classic script, so that a
// remembered theme is set before the first paint and never flashes the other one. Without it the page follows the
// system's setting. A browser that refuses storage still switches; it only forgets the choice.
;(function () {
  var KEY = 'jabara-theme'
  var root = document.documentElement

  function apply(choice) {
    if (choice !== 'light' && choice !== 'dark') choice = null
    if (choice) root.setAttribute('data-theme', choice)
    else root.removeAttribute('data-theme')
    // A browser paints its own bar in the theme-color of the matching media query; a choice makes one of them match.
    var metas = document.querySelectorAll('meta[name="theme-color"][data-scheme]')
    for (var i = 0; i < metas.length; i++) {
      var scheme = metas[i].getAttribute('data-scheme')
      metas[i].setAttribute('media', choice ? (scheme === choice ? 'all' : 'not all') : '(prefers-color-scheme: ' + scheme + ')')
    }
    return choice
  }

  function stored() {
    try {
      return localStorage.getItem(KEY)
    } catch (e) {
      return null
    }
  }

  function check() {
    var current = document.querySelector('input[name="theme"][value="' + (root.getAttribute('data-theme') || 'system') + '"]')
    if (current) current.checked = true
  }

  apply(stored())
  root.setAttribute('data-js', '')

  document.addEventListener('change', function (event) {
    var input = event.target
    if (!input || input.name !== 'theme') return
    var choice = apply(input.value)
    try {
      if (choice) localStorage.setItem(KEY, choice)
      else localStorage.removeItem(KEY)
    } catch (e) {}
  })

  document.addEventListener('DOMContentLoaded', check)
  // Links open other pages in new tabs, and Back restores a page from the cache: a choice made there reaches this page.
  function follow() {
    apply(stored())
    check()
  }
  window.addEventListener('storage', function (event) {
    if (event.key === KEY || event.key === null) follow()
  })
  window.addEventListener('pageshow', function (event) {
    if (event.persisted) follow()
  })
})()

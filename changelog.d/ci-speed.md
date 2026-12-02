### Changed

- Continuous integration answers sooner: the browser tests run in Playwright's container image instead of installing browsers and their system packages, a pull request that changes only the documentation or the web app's unit tests skips them, the integration tests run beside the other library tests, a new push to a pull request cancels the run of the commit it replaces, and a newer push to `main` cancels the checks still running for an older one.

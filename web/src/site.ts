export const REPO_URL = 'https://github.com/iamtatsuki05/jabara'

/** Flip this to true when the package is on PyPI; the install line on the project page follows. */
export const PUBLISHED_ON_PYPI = false

export const INSTALL_COMMAND = PUBLISHED_ON_PYPI ? 'pip install jabara' : `pip install git+${REPO_URL}`

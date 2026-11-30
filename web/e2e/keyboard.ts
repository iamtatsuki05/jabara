/**
 * The key that moves focus through every control. Safari on macOS, and Playwright's WebKit there, moves Tab only
 * between text fields and elements with a tabindex unless Option is held; a keyboard user of Safari holds it.
 */
export const tabKey = (browserName: string) => (browserName === 'webkit' && process.platform === 'darwin' ? 'Alt+Tab' : 'Tab')

import logging
import os
import platform
import random
import subprocess
import time
from base64 import b64decode

import requests
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions
from selenium.webdriver.support.ui import WebDriverWait

from guideatlas.pipeline.config import config

logger = logging.getLogger(__name__)

_STEALTH_SCRIPT = """
// Core webdriver detection
Object.defineProperty(navigator, 'webdriver', {get: () => undefined});

// Plugins
Object.defineProperty(navigator, 'plugins', {
    get: () => [
        {name: 'PDF Viewer', filename: 'internal-pdf-viewer'},
        {name: 'OpenH264 Video Codec', filename: 'gpucrash'},
    ]
});

// MimeType array to mirror plugins length
Object.defineProperty(navigator, 'mimeTypes', {
    get: () => [
        {type: 'application/pdf', suffixes: 'pdf', description: 'Portable Document Format'},
    ]
});

// Languages
Object.defineProperty(navigator, 'languages', {
    get: () => ['en-US', 'en']
});

// Touch points
Object.defineProperty(navigator, 'maxTouchPoints', {
    get: () => 0
});

// Hardware concurrency
Object.defineProperty(navigator, 'hardwareConcurrency', {
    get: () => 4
});

// Device memory
Object.defineProperty(navigator, 'deviceMemory', {
    get: () => 8
});

// Vendor
Object.defineProperty(navigator, 'vendor', {
    get: () => ''
});

// Vendor sub
Object.defineProperty(navigator, 'vendorSub', {
    get: () => ''
});

// Platform consistency
Object.defineProperty(navigator, 'platform', {
    get: () => navigator.userAgent.includes('Macintosh') ? 'MacIntel'
        : navigator.userAgent.includes('Win') ? 'Win32'
        : 'Linux x86_64'
});

// Permissions proxy
Object.defineProperty(navigator, 'permissions', {
    get: () => new Proxy(navigator.permissions, {
        get: (target, method) => {
            if (method === 'query') {
                return Promise.resolve({state: 'prompt'});
            }
            return target[method];
        }
    })
});

// Network Information API
Object.defineProperty(navigator, 'connection', {
    get: () => ({
        effectiveType: '4g',
        rtt: 50,
        downlink: 10,
        saveData: false,
        addEventListener: () => {},
        removeEventListener: () => {},
    })
});

// window.chrome — some sites check for this; stub it
if (typeof window.chrome === 'undefined') {
    window.chrome = {
        runtime: {
            onMessage: {addListener: () => {}, hasListener: () => false},
            onConnect: {addListener: () => {}, hasListener: () => false},
            connect: () => ({
                onMessage: {addListener: () => {}},
                onDisconnect: {addListener: () => {}},
                postMessage: () => {},
            }),
            sendMessage: () => {},
        },
        loadTimes: function() {},
        csi: function() {},
        app: {
            isInstalled: false,
            InstallState: {
                'DISABLED': 'disabled',
                'INSTALLED': 'installed',
                'NOT_INSTALLED': 'not_installed'
            },
            InstallingState: {
                'NONE': 'none',
                'INSTALLED': 'installed',
                'INSTALLING': 'installing'
            },
            gettingDetails: () => null,
        },
    };
}

// WebGL vendor/renderer spoofing
const getParameter = WebGLRenderingContext.prototype.getParameter;
WebGLRenderingContext.prototype.getParameter = function(param) {
    if (param === 37445) return 'Google Inc. (NVIDIA)';
    if (param === 37446) return 'ANGLE (NVIDIA, NVIDIA GeForce RTX 3080 Direct3D11, D3D11)';
    return getParameter.apply(this, arguments);
};

// WebGL2 spoofing
const getParameter2 = WebGL2RenderingContext.prototype.getParameter;
WebGL2RenderingContext.prototype.getParameter = function(param) {
    if (param === 37445) return 'Google Inc. (NVIDIA)';
    if (param === 37446) return 'ANGLE (NVIDIA, NVIDIA GeForce RTX 3080 Direct3D11, D3D11)';
    return getParameter2.apply(this, arguments);
};

// Canvas fingerprint noise
const origToBlob = HTMLCanvasElement.prototype.toBlob;
HTMLCanvasElement.prototype.toBlob = function(callback, type, quality) {
    const ctx = this.getContext('2d');
    if (ctx) {
        ctx.fillRect(0, 0, this.width, this.height);
    }
    origToBlob.call(this, callback, type, quality);
};

// Intl.DateTimeFormat timezone override
Object.defineProperty(Intl, 'DateTimeFormat', {
    value: new Proxy(Intl.DateTimeFormat, {
        construct: (target, args) => {
            const instance = Reflect.construct(target, args);
            instance.resolvedOptions = new Proxy(instance.resolvedOptions, {
                get: (t, p) => {
                    if (p === 'timeZone') return 'America/New_York';
                    return t[p];
                }
            });
            return instance;
        }
    })
});

// Notification permission
const originalQuery = window.navigator.permissions.query;
window.navigator.permissions.query = (params) =>
    params.name === 'notifications'
        ? originalQuery(params)
        : Promise.resolve({state: Notification.permission});

// Override toString for patched functions to avoid detection
const fnToString = Function.toString;
Function.prototype.toString = function() {
    if (this === getParameter) return 'function getParameter() { [native code] }';
    if (this === getParameter2) return 'function getParameter() { [native code] }';
    if (this === origToBlob) return 'function toBlob() { [native code] }';
    return fnToString.apply(this, arguments);
};

// Shadow DOM — prevent detection
const originalAttachShadow = Element.prototype.attachShadow;
Element.prototype.attachShadow = function(options) {
    return originalAttachShadow.call(this, {...options, mode: 'open'});
};

"""


class CloudflareBypassError(Exception):
    """Raised when Cloudflare challenge cannot be bypassed."""

    pass


class BrowserFetcher:
    """Manages a Selenium Chrome WebDriver instance for page fetching."""

    def __init__(
        self,
        chrome_path: str | None = None,
        chrome_user_data_dir: str | None = None,
        chrome_profile_directory: str | None = None,
    ) -> None:
        self._chrome_path: str = chrome_path or os.environ.get(
            "CHROME_PATH",
            "",
        )
        self._chrome_user_data_dir = chrome_user_data_dir or os.environ.get(
            "CHROME_USER_DATA_DIR",
            "",
        )
        self._chrome_profile_directory = chrome_profile_directory or os.environ.get(
            "CHROME_PROFILE_DIRECTORY",
            "",
        )
        self._driver: webdriver.Chrome | None = None
        self._http_session = requests.Session()

    @staticmethod
    def _setup_xvfb() -> str | None:
        """Start xvfb virtual display if running on Linux without a display.

        Returns the DISPLAY value if xvfb was started, None otherwise.
        """
        if platform.system() != "Linux":
            return None

        display = os.environ.get("DISPLAY")
        if display:
            return None

        try:
            subprocess.run(
                ["which", "Xvfb"],
                capture_output=True,
                text=True,
                timeout=5,
            ).check_returncode()
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError):  # noqa: E501
            logger.warning("Xvfb not found — running without virtual display")
            return None

        display_num = random.randint(90, 99)
        display_val = f":{display_num}"
        try:
            subprocess.Popen(
                ["Xvfb", display_val, "-screen", "0", "1920x1080x24"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(0.5)
            logger.info("Started Xvfb on %s", display_val)
            return display_val
        except OSError as e:
            logger.warning("Failed to start Xvfb: %s", e)
            return None

    def _configure_options(self, opts: Options) -> None:
        """Set Chrome options for anti-detection and performance."""
        opts.add_argument("--disable-blink-features=AutomationControlled")
        opts.add_argument("--lang=en-US")
        opts.add_argument("--window-size=1920,1080")
        opts.add_argument("--start-maximized")

        opts.add_experimental_option("excludeSwitches", ["enable-automation"])
        opts.add_experimental_option("useAutomationExtension", False)
        opts.add_experimental_option(
            "prefs",
            {
                "intl.accept_languages": "en-US,en",
                "credentials_enable_service": False,
                "profile.password_manager_enabled": False,
            },
        )

        if self._chrome_user_data_dir:
            opts.add_argument(f"--user-data-dir={self._chrome_user_data_dir}")
        if self._chrome_profile_directory:
            opts.add_argument(f"--profile-directory={self._chrome_profile_directory}")

    def _create_driver(self) -> webdriver.Chrome:
        opts = Options()

        # Binary location (if custom Chrome path provided)
        if self._chrome_path:
            opts.binary_location = self._chrome_path

        # Headless option — disabled for better anti-detection.
        # Use xvfb for headless-like environment on Linux.
        # opts.add_argument("--headless")

        self._configure_options(opts)

        # Service config
        service = Service()
        driver = webdriver.Chrome(options=opts, service=service)

        # Inject stealth script via CDP.
        try:
            driver.execute_cdp_cmd(
                "Page.addScriptToEvaluateOnNewDocument",
                {"source": _STEALTH_SCRIPT},
            )
        except Exception:
            logger.info("CDP not available, using alternative stealth injection")

        return driver

    def _initialize_driver(self) -> webdriver.Chrome:
        if self._driver is not None:
            return self._driver

        xvfb_display = self._setup_xvfb()
        if xvfb_display:
            os.environ["DISPLAY"] = xvfb_display

        self._driver = self._create_driver()
        return self._driver

    def get_request_context(self) -> tuple[dict[str, str], dict[str, str]]:
        """Return headers and cookies from the active browser session.

        This allows non-Selenium requests (such as image downloads) to reuse
        the same Cloudflare-cleared session.
        """
        driver = self._driver
        if driver is None:
            return {}, {}

        headers: dict[str, str] = {
            "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8"
        }
        try:
            user_agent = driver.execute_script("return navigator.userAgent")
            if isinstance(user_agent, str) and user_agent:
                headers["User-Agent"] = user_agent
        except Exception:
            logger.debug("Failed to read browser user-agent", exc_info=True)

        cookies: dict[str, str] = {}
        try:
            for cookie in driver.get_cookies():
                name = cookie.get("name")
                value = cookie.get("value")
                if isinstance(name, str) and name and isinstance(value, str):
                    cookies[name] = value
        except Exception:
            logger.debug("Failed to read browser cookies", exc_info=True)

        return headers, cookies

    def _sync_http_session_from_browser(self) -> None:
        """Sync browser user-agent and cookies into the persistent HTTP session."""
        headers, cookies = self.get_request_context()

        if "User-Agent" in headers:
            self._http_session.headers["User-Agent"] = headers["User-Agent"]

        for name, value in cookies.items():
            self._http_session.cookies.set(name, value)

    def download_binary(
        self,
        url: str,
        timeout: int = 30,
        referer: str | None = None,
    ) -> bytes | None:
        """Download binary content using a shared HTTP session.

        The session is synchronized with cookies and user-agent from the active
        Selenium browser, so table/figure image requests stay in the same
        Cloudflare-cleared session context.
        """
        browser_bytes = self._download_binary_via_browser(url)
        if browser_bytes is not None:
            return browser_bytes

        self._sync_http_session_from_browser()

        headers = {
            "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8"
        }
        if referer:
            headers["Referer"] = referer

        try:
            response = self._http_session.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
            return response.content
        except requests.RequestException as exc:
            logger.error("Failed to download binary from %s: %s", url, exc)
            return None

    def _download_binary_via_browser(self, url: str) -> bytes | None:
        """Try downloading binary via the active browser network stack.

        This keeps TLS/browser fingerprint and Cloudflare session aligned with
        the current Selenium page.
        """
        driver = self._driver
        if driver is None:
            return None

        try:
            payload = driver.execute_async_script(
                """
                const targetUrl = arguments[0];
                const done = arguments[arguments.length - 1];
                fetch(targetUrl, {credentials: 'include', cache: 'no-store'})
                    .then((response) => {
                        if (!response.ok) {
                            throw new Error(`HTTP ${response.status}`);
                        }
                        return response.arrayBuffer();
                    })
                    .then((buffer) => {
                        const bytes = new Uint8Array(buffer);
                        let binary = '';
                        const chunkSize = 0x8000;
                        for (let i = 0; i < bytes.length; i += chunkSize) {
                            binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
                        }
                        done({ok: true, data: btoa(binary)});
                    })
                    .catch((error) => {
                        done({ok: false, error: String(error)});
                    });
                """,
                url,
            )
        except Exception:
            logger.debug("Browser fetch for %s failed", url, exc_info=True)
            return None

        if not isinstance(payload, dict):
            return None
        if not payload.get("ok"):
            logger.debug("Browser fetch returned error for %s: %s", url, payload.get("error"))
            return None

        data = payload.get("data")
        if not isinstance(data, str):
            return None

        try:
            return b64decode(data)
        except Exception:
            logger.debug("Failed to decode browser binary payload for %s", url, exc_info=True)
            return None

    @staticmethod
    def is_cloudflare_challenge(html: str) -> bool:
        html_lower = html.lower()
        indicators = [
            "just a moment",
            "validate user",
            "please turn javascript on",
            "ray id",
            "challenges.cloudflare.com",
            "cf-chl",
            "cf-browser-verification",
            "attention required",
            "checking your browser",
            "captcha",
        ]
        return any(indicator in html_lower for indicator in indicators)

    @staticmethod
    def _is_hard_block(html: str) -> bool:
        html_lower = html.lower()
        return (
            "access denied" in html_lower
            or "error 1020" in html_lower
            or "blocked" in html_lower and "cloudflare" in html_lower
        )

    @staticmethod
    def has_cf_clearance(driver: webdriver.Chrome) -> bool:
        cookies = driver.get_cookies()
        return any(c.get("name") == "cf_clearance" for c in cookies)

    def _wait_for_challenge_resolution(
        self, driver: webdriver.Chrome, timeout: int
    ) -> bool:
        """Wait for Cloudflare challenge to resolve using explicit waits.

        Attempts multiple strategies in order:
        1. Wait for cf_clearance cookie
        2. Wait for challenge iframe to disappear
        3. Fallback to HTML content check

        Returns True if challenge resolved, False otherwise.
        """
        start = time.time()
        while time.time() - start < timeout:
            if self.has_cf_clearance(driver):
                return True

            try:
                WebDriverWait(
                    driver,
                    config.scraper.cloudflare.clearance_check_interval + 1,
                ).until(
                    expected_conditions.invisibility_of_element_located(
                        ("id", "challenge-running")
                    )
                )
                if not self.is_cloudflare_challenge(driver.page_source):
                    return True
            except Exception:
                pass

            try:
                WebDriverWait(
                    driver,
                    config.scraper.cloudflare.clearance_check_interval + 1,
                ).until(
                    expected_conditions.invisibility_of_element_located(
                        ("id", "turnstile-wrapper")
                    )
                )
                if not self.is_cloudflare_challenge(driver.page_source):
                    return True
            except Exception:
                pass

            if not self.is_cloudflare_challenge(driver.page_source):
                return True

            time.sleep(config.scraper.cloudflare.clearance_check_interval)

        return not self.is_cloudflare_challenge(driver.page_source)

    def _do_fetch(
        self, driver: webdriver.Chrome, url: str, max_retries: int
    ) -> str:
        nav_timeout = (
            config.scraper.cloudflare.initial_wait
            + config.scraper.cloudflare.challenge_timeout
            + 10
        )
        for attempt in range(max_retries):
            try:
                driver.get(url)
                WebDriverWait(driver, nav_timeout).until(
                    expected_conditions.presence_of_element_located(
                        (By.TAG_NAME, "body")
                    )
                )
            except Exception:
                logger.warning(
                    "Navigation error for %s (attempt %d/%d)",
                    url,
                    attempt + 1,
                    max_retries,
                    exc_info=True,
                )
                continue

            time.sleep(config.scraper.cloudflare.initial_wait)

            page_html = driver.page_source
            if not self.is_cloudflare_challenge(page_html):
                return page_html

            logger.info(
                "Cloudflare challenge detected (attempt %d/%d), waiting for resolution...",
                attempt + 1,
                max_retries,
            )
            resolved = self._wait_for_challenge_resolution(
                driver, config.scraper.cloudflare.challenge_timeout
            )

            if not resolved:
                logger.warning(
                    "Challenge unresolved, trying page reload (attempt %d/%d)",
                    attempt + 1,
                    max_retries,
                )
                driver.refresh()
                WebDriverWait(driver, nav_timeout).until(
                    expected_conditions.presence_of_element_located(
                        (By.TAG_NAME, "body")
                    )
                )
                time.sleep(config.scraper.cloudflare.reload_wait)
                resolved = self._wait_for_challenge_resolution(
                    driver, config.scraper.cloudflare.challenge_timeout
                )

            if resolved:
                resolved_html = driver.page_source
                if self._is_hard_block(resolved_html):
                    logger.warning(
                        "Hard block persisted after challenge flow for %s "
                        "(attempt %d/%d)",
                        url,
                        attempt + 1,
                        max_retries,
                    )
                    continue
                return resolved_html

            logger.warning(
                "Cloudflare challenge did not resolve for %s (attempt %d/%d)",
                url,
                attempt + 1,
                max_retries,
            )

        logger.error(
            "Failed to bypass Cloudflare for %s after %d attempts", url, max_retries
        )
        raise CloudflareBypassError(
            f"Failed to bypass Cloudflare for {url} after {max_retries} attempts"
        )

    def fetch_page(self, url: str, max_retries: int = 3) -> str:
        driver = self._initialize_driver()
        return self._do_fetch(driver, url, max_retries)

    def close(self) -> None:
        if self._driver is not None:
            try:
                self._driver.quit()
            except Exception:
                logger.warning("Error closing browser driver", exc_info=True)
            finally:
                self._driver = None
        self._http_session.close()

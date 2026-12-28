"""Tests for guideatlas.scraper.browser module."""

from unittest.mock import MagicMock, patch

from guideatlas.scraper.browser import _STEALTH_SCRIPT, BrowserFetcher


class TestIsCloudflareChallenge:
    def test_detects_just_a_moment(self) -> None:
        assert BrowserFetcher.is_cloudflare_challenge(
            "<html>Just a moment and we'll get you to your destination</html>"
        )

    def test_detects_validate_user(self) -> None:
        assert BrowserFetcher.is_cloudflare_challenge(
            "<html>Validate User - Please complete the task</html>"
        )

    def test_detects_javascript_prompt(self) -> None:
        assert BrowserFetcher.is_cloudflare_challenge(
            "<html>Please turn JavaScript on</html>"
        )

    def test_detects_ray_id(self) -> None:
        assert BrowserFetcher.is_cloudflare_challenge(
            "<html>Ray ID: abc123</html>"
        )

    def test_detects_cloudflare_domain(self) -> None:
        assert BrowserFetcher.is_cloudflare_challenge(
            "<html>challenges.cloudflare.com</html>"
        )

    def test_normal_page_is_not_challenge(self) -> None:
        html = "<html><body><h1>European Heart Journal</h1></body></html>"
        assert not BrowserFetcher.is_cloudflare_challenge(html)

    def test_empty_html_is_not_challenge(self) -> None:
        assert not BrowserFetcher.is_cloudflare_challenge("")

    def test_mixed_content_with_indicator(self) -> None:
        html = (
            "<html><body><p>Some content</p>"
            "<script>Ray ID: xyz789</script></body></html>"
        )
        assert BrowserFetcher.is_cloudflare_challenge(html)

    def test_detection_is_case_insensitive(self) -> None:
        html = "<html><body>JUST A MOMENT</body></html>"
        assert BrowserFetcher.is_cloudflare_challenge(html)


class TestHardBlockDetection:
    def test_detects_error_1020_block(self) -> None:
        html = "<html><body>Error 1020: Access denied</body></html>"
        assert BrowserFetcher._is_hard_block(html)

    def test_detects_non_block_content(self) -> None:
        html = "<html><body>Normal article body</body></html>"
        assert not BrowserFetcher._is_hard_block(html)


class TestCfClearance:
    def test_detects_cf_clearance_cookie(self) -> None:
        mock_driver = MagicMock()
        mock_driver.get_cookies.return_value = [
            {"name": "cf_clearance", "value": "abc123"},
            {"name": "other", "value": "xyz"},
        ]
        assert BrowserFetcher.has_cf_clearance(mock_driver)

    def test_no_cf_clearance_cookie(self) -> None:
        mock_driver = MagicMock()
        mock_driver.get_cookies.return_value = [
            {"name": "session", "value": "abc123"},
            {"name": "other", "value": "xyz"},
        ]
        assert not BrowserFetcher.has_cf_clearance(mock_driver)

    def test_empty_cookies(self) -> None:
        mock_driver = MagicMock()
        mock_driver.get_cookies.return_value = []
        assert not BrowserFetcher.has_cf_clearance(mock_driver)


class TestStealthScript:
    def test_stealth_script_contains_webdriver_override(self) -> None:
        assert "'webdriver'" in _STEALTH_SCRIPT
        assert "undefined" in _STEALTH_SCRIPT

    def test_stealth_script_contains_plugins_override(self) -> None:
        assert "'plugins'" in _STEALTH_SCRIPT

    def test_stealth_script_contains_languages_override(self) -> None:
        assert "'languages'" in _STEALTH_SCRIPT

    def test_stealth_script_contains_chrome_object(self) -> None:
        assert "window.chrome" in _STEALTH_SCRIPT

    def test_stealth_script_contains_permissions_override(self) -> None:
        assert "'permissions'" in _STEALTH_SCRIPT

    def test_stealth_script_contains_hardware_concurrency(self) -> None:
        assert "'hardwareConcurrency'" in _STEALTH_SCRIPT

    def test_stealth_script_contains_datetime_override(self) -> None:
        assert "DateTimeFormat" in _STEALTH_SCRIPT

    def test_stealth_script_contains_webgl_spoofing(self) -> None:
        assert "getParameter" in _STEALTH_SCRIPT

    def test_stealth_script_contains_connection_api(self) -> None:
        assert "effectiveType" in _STEALTH_SCRIPT

class TestBrowserFetcherDriver:
    @patch("guideatlas.scraper.browser.webdriver.Chrome")
    def test_create_driver(self, mock_chrome: MagicMock) -> None:
        mock_driver = MagicMock()
        mock_chrome.return_value = mock_driver

        fetcher = BrowserFetcher()
        driver = fetcher._create_driver()

        assert driver is mock_driver

    @patch("guideatlas.scraper.browser.webdriver.Chrome")
    def test_create_driver_runs_stealth_script(self, mock_chrome: MagicMock) -> None:
        mock_driver = MagicMock()
        mock_chrome.return_value = mock_driver

        fetcher = BrowserFetcher()
        fetcher._create_driver()

        mock_driver.execute_cdp_cmd.assert_called_once_with(
            "Page.addScriptToEvaluateOnNewDocument",
            {
                "source": _STEALTH_SCRIPT,
            },
        )

    @patch("guideatlas.scraper.browser.time.sleep")
    @patch("guideatlas.scraper.browser.webdriver.Chrome")
    def test_fetch_page_returns_html(
        self, mock_chrome: MagicMock, mock_sleep: MagicMock
    ) -> None:
        mock_driver = MagicMock()
        mock_driver.page_source = "<html><body>content</body></html>"
        mock_chrome.return_value = mock_driver

        fetcher = BrowserFetcher()
        result = fetcher.fetch_page("http://example.com", max_retries=1)

        assert result == "<html><body>content</body></html>"


class TestWaitForChallengeResolution:
    @patch("guideatlas.scraper.browser.webdriver.Chrome")
    def test_resolves_when_cf_clearance_present(
        self, mock_chrome: MagicMock
    ) -> None:
        mock_driver = MagicMock()
        mock_driver.get_cookies.return_value = [
            {"name": "cf_clearance", "value": "abc123"}
        ]
        mock_chrome.return_value = mock_driver

        fetcher = BrowserFetcher()
        result = fetcher._wait_for_challenge_resolution(mock_driver, timeout=5)

        assert result is True

    @patch("guideatlas.scraper.browser.time.sleep")
    @patch("guideatlas.scraper.browser.webdriver.Chrome")
    def test_resolves_when_challenge_html_gone(
        self, mock_chrome: MagicMock, mock_sleep: MagicMock
    ) -> None:
        mock_driver = MagicMock()
        mock_driver.get_cookies.return_value = []
        mock_driver.page_source = "<html><body>Normal content</body></html>"
        mock_chrome.return_value = mock_driver

        fetcher = BrowserFetcher()
        with patch("guideatlas.scraper.browser.WebDriverWait") as mock_wait:
            mock_wait.side_effect = Exception("timeout")
            result = fetcher._wait_for_challenge_resolution(mock_driver, timeout=2)

        assert result is True

    @patch("guideatlas.scraper.browser.webdriver.Chrome")
    def test_does_not_resolve_when_challenge_persists(
        self, mock_chrome: MagicMock
    ) -> None:
        mock_driver = MagicMock()
        mock_driver.get_cookies.return_value = []
        mock_driver.page_source = "Just a moment"
        mock_chrome.return_value = mock_driver

        fetcher = BrowserFetcher()
        with (
            patch("guideatlas.scraper.browser.WebDriverWait") as mock_wait,
            patch("time.sleep"),
        ):
            mock_wait.side_effect = Exception("timeout")
            result = fetcher._wait_for_challenge_resolution(
                mock_driver, timeout=1
            )

        assert result is False

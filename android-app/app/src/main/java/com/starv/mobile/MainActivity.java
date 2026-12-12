package com.starv.mobile;

import android.Manifest;
import android.annotation.SuppressLint;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Bundle;
import android.text.InputType;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.ViewGroup;
import android.webkit.CookieManager;
import android.webkit.PermissionRequest;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.TextView;

public class MainActivity extends Activity {

    private static final String PREFS_NAME = "starv_android_prefs";
    private static final String KEY_SERVER_URL = "server_url";
    private static final String DEFAULT_SERVER_URL = "http://10.0.2.2:8000";
    private static final String OFFLINE_ASSET_URL = "file:///android_asset/www/offline.html";
    private static final int REQ_RECORD_AUDIO = 1001;

    private WebView webView;
    private TextView urlSubtitle;
    private String currentServerUrl;
    private PermissionRequest pendingWebPermissionRequest;

    @SuppressLint("SetJavaScriptEnabled")
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        SharedPreferences prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE);
        currentServerUrl = sanitizeUrl(prefs.getString(KEY_SERVER_URL, DEFAULT_SERVER_URL));

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#06111C"));
        root.setLayoutParams(new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT
        ));

        LinearLayout topBar = buildTopBar();
        root.addView(topBar);

        webView = new WebView(this);
        LinearLayout.LayoutParams webParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                0,
                1.0f
        );
        webView.setLayoutParams(webParams);
        webView.setBackgroundColor(Color.parseColor("#06111C"));
        configureWebView();
        root.addView(webView);

        setContentView(root);
        loadTargetUrl(currentServerUrl);
    }

    private LinearLayout buildTopBar() {
        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        bar.setBackgroundColor(Color.parseColor("#0A1A2B"));
        int padH = dp(12);
        int padV = dp(8);
        bar.setPadding(padH, padV, padH, padV);

        LinearLayout titleCol = new LinearLayout(this);
        titleCol.setOrientation(LinearLayout.VERTICAL);
        titleCol.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.0f));

        TextView title = new TextView(this);
        title.setText("STARV AI");
        title.setTextColor(Color.parseColor("#54CFE8"));
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        titleCol.addView(title);

        urlSubtitle = new TextView(this);
        urlSubtitle.setText(currentServerUrl);
        urlSubtitle.setTextColor(Color.parseColor("#9AC0D4"));
        urlSubtitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        urlSubtitle.setSingleLine(true);
        titleCol.addView(urlSubtitle);

        bar.addView(titleCol);

        Button serverBtn = makeBarButton(getString(R.string.server_btn));
        serverBtn.setOnClickListener(v -> showServerConfigDialog());
        bar.addView(serverBtn);

        Button reloadBtn = makeBarButton(getString(R.string.reload_btn));
        LinearLayout.LayoutParams reloadLp = (LinearLayout.LayoutParams) reloadBtn.getLayoutParams();
        reloadLp.leftMargin = dp(8);
        reloadBtn.setLayoutParams(reloadLp);
        reloadBtn.setOnClickListener(v -> loadTargetUrl(currentServerUrl));
        bar.addView(reloadBtn);

        return bar;
    }

    private Button makeBarButton(String label) {
        Button btn = new Button(this);
        btn.setText(label);
        btn.setAllCaps(false);
        btn.setTextColor(Color.parseColor("#DFF8FF"));
        btn.setBackgroundColor(Color.parseColor("#11344D"));
        btn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        int padH = dp(12);
        int padV = dp(4);
        btn.setPadding(padH, padV, padH, padV);
        btn.setMinimumHeight(dp(34));
        btn.setLayoutParams(new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
        ));
        return btn;
    }

    @SuppressLint("SetJavaScriptEnabled")
    private void configureWebView() {
        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setDatabaseEnabled(true);
        settings.setAllowFileAccess(true);
        settings.setMediaPlaybackRequiresUserGesture(false);
        settings.setBuiltInZoomControls(false);
        settings.setUseWideViewPort(true);
        settings.setLoadWithOverviewMode(true);

        CookieManager cookies = CookieManager.getInstance();
        cookies.setAcceptCookie(true);
        cookies.setAcceptThirdPartyCookies(webView, true);

        webView.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                Uri target = request.getUrl();
                if (target == null) return false;
                String host = target.getHost() != null ? target.getHost() : "";
                Uri serverUri = Uri.parse(currentServerUrl);
                String serverHost = serverUri.getHost() != null ? serverUri.getHost() : "";
                if ("file".equals(target.getScheme()) || host.equalsIgnoreCase(serverHost)) {
                    return false;
                }
                Intent intent = new Intent(Intent.ACTION_VIEW, target);
                startActivity(intent);
                return true;
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                if (request.isForMainFrame()) {
                    view.loadUrl(OFFLINE_ASSET_URL);
                }
            }
        });

        webView.setWebChromeClient(new WebChromeClient() {
            @Override
            public void onPermissionRequest(PermissionRequest request) {
                String[] resources = request.getResources();
                boolean wantsAudio = false;
                for (String res : resources) {
                    if (PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(res)) {
                        wantsAudio = true;
                        break;
                    }
                }
                if (wantsAudio && checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                    pendingWebPermissionRequest = request;
                    requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, REQ_RECORD_AUDIO);
                    return;
                }
                request.grant(resources);
            }
        });
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQ_RECORD_AUDIO && pendingWebPermissionRequest != null) {
            if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                pendingWebPermissionRequest.grant(pendingWebPermissionRequest.getResources());
            } else {
                pendingWebPermissionRequest.deny();
            }
            pendingWebPermissionRequest = null;
        }
    }

    private void showServerConfigDialog() {
        final String[] presets = new String[]{
                "Android Emulator (http://10.0.2.2:8000)",
                "USB adb reverse (http://127.0.0.1:8000)",
                "Offline Setup Guide"
        };
        final String[] presetUrls = new String[]{
                "http://10.0.2.2:8000",
                "http://127.0.0.1:8000",
                OFFLINE_ASSET_URL
        };

        LinearLayout container = new LinearLayout(this);
        container.setOrientation(LinearLayout.VERTICAL);
        int pad = dp(16);
        container.setPadding(pad, pad, pad, pad);

        EditText input = new EditText(this);
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        input.setText(currentServerUrl);
        input.setHint("http://192.168.1.x:8000");
        container.addView(input);

        new AlertDialog.Builder(this)
                .setTitle("StarV Backend Server URL")
                .setItems(presets, (dialog, which) -> saveAndLoadUrl(presetUrls[which]))
                .setView(container)
                .setPositiveButton("Connect", (dialog, which) -> saveAndLoadUrl(input.getText().toString()))
                .setNegativeButton("Cancel", null)
                .show();
    }

    private void saveAndLoadUrl(String rawUrl) {
        String clean = sanitizeUrl(rawUrl);
        currentServerUrl = clean;
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
                .edit()
                .putString(KEY_SERVER_URL, clean)
                .apply();
        if (urlSubtitle != null) {
            urlSubtitle.setText(clean);
        }
        loadTargetUrl(clean);
    }

    private String sanitizeUrl(String rawUrl) {
        String trimmed = rawUrl == null ? "" : rawUrl.trim();
        if (trimmed.isEmpty()) {
            return DEFAULT_SERVER_URL;
        }
        if (trimmed.startsWith("file:///")) {
            return trimmed;
        }
        if (!trimmed.startsWith("http://") && !trimmed.startsWith("https://")) {
            trimmed = "http://" + trimmed;
        }
        return trimmed;
    }

    private void loadTargetUrl(String url) {
        if (webView != null) {
            webView.loadUrl(url);
        }
    }

    @Override
    public void onBackPressed() {
        if (webView != null && webView.canGoBack()) {
            webView.goBack();
        } else {
            super.onBackPressed();
        }
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }
}

package org.starv.examples;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public final class ManifestDigestIndex {
    private final Map<String, String> recordDigests = new LinkedHashMap<>();

    public static String sha256Hex(String text) {
        if (text == null) {
            throw new IllegalArgumentException("text must not be null");
        }
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            byte[] hashed = digest.digest(text.getBytes(StandardCharsets.UTF_8));
            StringBuilder sb = new StringBuilder(hashed.length * 2);
            for (byte b : hashed) {
                sb.append(String.format("%02x", b));
            }
            return sb.toString();
        } catch (NoSuchAlgorithmException ex) {
            throw new IllegalStateException("SHA-256 algorithm missing", ex);
        }
    }

    public boolean registerIfAbsent(String recordId, String payload) {
        if (recordId == null || recordId.isBlank()) {
            return false;
        }
        String hex = sha256Hex(payload);
        if (recordDigests.containsValue(hex) || recordDigests.containsKey(recordId)) {
            return false;
        }
        recordDigests.put(recordId, hex);
        return true;
    }

    public Map<String, String> snapshot() {
        return Collections.unmodifiableMap(new LinkedHashMap<>(recordDigests));
    }

    public List<String> findByPrefix(String prefix) {
        List<String> matches = new ArrayList<>();
        if (prefix == null) {
            return matches;
        }
        for (String key : recordDigests.keySet()) {
            if (key.startsWith(prefix)) {
                matches.add(key);
            }
        }
        return matches;
    }
}

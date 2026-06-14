# Refreshes the Stitch remote-MCP bearer token.
# Google's Stitch MCP access token expires every ~1 hour, so run this whenever
# the Stitch MCP starts returning 401s, then restart your MCP client.
#
#   .\refresh-stitch-token.ps1
#
$gcloud = "C:\Program Files (x86)\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"
$token = (& $gcloud auth print-access-token).Trim()
if ($token.Length -gt 100) {
    [System.Environment]::SetEnvironmentVariable("STITCH_TOKEN", $token, "User")
    Write-Host "STITCH_TOKEN refreshed (length $($token.Length)). Restart your MCP client to apply." -ForegroundColor Green
} else {
    Write-Host "Failed to get token. Run: gcloud auth login" -ForegroundColor Red
    Write-Host $token
}

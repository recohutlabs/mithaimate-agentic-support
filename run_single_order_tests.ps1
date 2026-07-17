$ErrorActionPreference = "Stop"

Write-Host "Running MithaiMate single-order regression suite..." -ForegroundColor Cyan
py -3.12 -m support_bot.evals.single_order_suite --verbose

if ($LASTEXITCODE -ne 0) {
    Write-Host "Single-order regression failed. Review data/test_reports/single_order_report.json" -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host "All single-order regression suites passed." -ForegroundColor Green

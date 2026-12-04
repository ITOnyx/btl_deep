// Chụp màn hình các chức năng app (Pha 3 hoàn thiện) bằng puppeteer + Chrome có sẵn.
// Cần app đang chạy:  .venv_siglip2\Scripts\python -m streamlit run app/main.py --server.port 8511 --server.headless true
// Chạy:  node scripts/screenshot_app.mjs <thư mục node_modules có puppeteer> <thư mục ảnh ra> [url]
import { createRequire } from "module";
import path from "path";

const [, , nodeModules, outDir, stepsArg = "1,2,3,4,5,6,7,8,9", url = "http://127.0.0.1:8511"] = process.argv;
const STEPS = new Set(stepsArg.split(",").map(Number));
const require = createRequire(path.join(nodeModules, "noop.js"));
const puppeteer = require("puppeteer");
const CHROME = "C:/Program Files/Google/Chrome/Application/chrome.exe";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function waitText(page, text, timeout = 120000) {
  await page.waitForFunction((t) => document.body && document.body.innerText.includes(t), { timeout, polling: 500 }, text);
}
async function idle(page, extra = 800) {
  // Streamlit đang chạy -> có widget "stStatusWidget"; chờ nó biến mất
  await page.waitForFunction(() => !document.querySelector('[data-testid="stStatusWidget"]'), { timeout: 240000, polling: 300 })
    .catch(() => {});
  await sleep(extra);
}
async function clickText(page, selector, text, nth = 0) {
  const ok = await page.evaluate((sel, t, n) => {
    const els = [...document.querySelectorAll(sel)].filter((e) => e.innerText && e.innerText.trim().includes(t) && e.offsetParent);
    if (els.length <= n) return false;
    els[n].scrollIntoView({ block: "center" });
    els[n].click();
    return true;
  }, selector, text, nth);
  if (!ok) throw new Error(`Không tìm thấy ${selector} chứa "${text}"`);
}
async function tab(page, name) { await clickText(page, '[role="tab"]', name); await idle(page); }
async function shot(page, name) {
  const p = path.join(outDir, name);
  await page.screenshot({ path: p, fullPage: true });
  console.log("đã chụp", p);
}
async function typeInto(page, ariaLabel, text, nth = 0) {
  const handles = await page.$$(`input[aria-label="${ariaLabel}"]`);
  const h = handles[nth];
  await h.click();
  await page.keyboard.down("Control"); await page.keyboard.press("KeyA"); await page.keyboard.up("Control");
  await page.keyboard.press("Backspace");
  await h.type(text, { delay: 15 });
}

const browser = await puppeteer.launch({ executablePath: CHROME, headless: "new", args: ["--no-sandbox"], protocolTimeout: 900000,
  defaultViewport: { width: 1440, height: 1000, deviceScaleFactor: 1 } });
const page = await browser.newPage();
await page.goto(url, { waitUntil: "networkidle2", timeout: 120000 });
await waitText(page, "Văn bản", 900000);
await page.waitForSelector('input[aria-label="Mô tả sản phẩm"]', { timeout: 900000 });
await idle(page, 1500);

// 1. Text->Ảnh, câu không dấu
if (STEPS.has(1)) { try {
await typeInto(page, "Mô tả sản phẩm", "ao so mi nam mau xanh");
await page.keyboard.press("Enter");
await waitText(page, "Tìm thấy"); await idle(page, 2500);
await shot(page, "app_t2i.png");
} catch (e) { console.log('BƯỚC 1 LỖI:', String(e.message).slice(0, 200)); } }

// 2. Bộ lọc: mở, chọn giá trị đầu của "Màu"
if (STEPS.has(2)) { try {
await clickText(page, "summary, details > summary, [data-testid='stExpander'] summary", "Bộ lọc");
await idle(page);
const ms = await page.$$('[data-testid="stMultiSelect"]');
if (ms.length >= 3) {
  await ms[2].click(); await sleep(600);
  await page.keyboard.press("Enter"); await idle(page, 1500);
  await page.keyboard.press("Escape"); await sleep(400);
}
await shot(page, "app_filter.png");
// bỏ lọc để các bước sau dùng đủ kết quả
if (ms.length >= 3) {
  await page.evaluate(() => {
    const b = document.querySelectorAll('[data-testid="stMultiSelect"]')[2]?.querySelector('[role="button"][aria-label*="Clear"], svg[title="Clear all"]');
    if (b) b.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  await idle(page);
}
} catch (e) { console.log('BƯỚC 2 LỖI:', String(e.message).slice(0, 200)); } }

// 3. Trang chi tiết + tìm tương tự (thẻ đầu tiên)
if (STEPS.has(3)) { try {
await clickText(page, '[data-testid="stPopover"] button', "Chi tiết", 0);
await sleep(800);
await clickText(page, "button", "Xem chi tiết & tìm tương tự", 0);
await waitText(page, "Sản phẩm tương tự"); await idle(page, 3000);
await page.mouse.click(900, 95); await sleep(1500);  // đóng popover còn mở phía trên hộp thoại
await page.screenshot({ path: path.join(outDir, "app_detail_similar.png"), clip: { x: 0, y: 0, width: 1440, height: 1000 } });
console.log("đã chụp app_detail_similar.png");
await page.keyboard.press("Escape"); await idle(page, 1200);
} catch (e) { console.log('BƯỚC 3 LỖI:', String(e.message).slice(0, 200)); } }

// 4. Phân trang: tăng "Số lượng kết quả" lên 30 bằng phím mũi tên trên slider
if (STEPS.has(4)) { try {
const slider = await page.$('[data-testid="stSidebar"] [data-testid="stSlider"] [tabindex="0"]');
if (slider) {
  await slider.click(); await sleep(300);
  for (let i = 0; i < 20; i++) await page.keyboard.press("ArrowRight");
  await idle(page, 1000);
  await typeInto(page, "Mô tả sản phẩm", "ao so mi nam mau xanh");
  await page.keyboard.press("Enter");
  await waitText(page, "Trang 1 /"); await idle(page, 2500);
  await clickText(page, "button", "Trang sau", 0); await waitText(page, "Trang 2 /"); await sleep(8000);
  await shot(page, "app_pagination.png");
}
} catch (e) { console.log('BƯỚC 4 LỖI:', String(e.message).slice(0, 200)); } }

// 5. Gợi ý khi câu không thuộc lĩnh vực thời trang
if (STEPS.has(5)) { try {
await typeInto(page, "Mô tả sản phẩm", "thời tiết hôm nay thế nào");
await page.keyboard.press("Enter");
await waitText(page, "Không nhận ra loại sản phẩm thời trang"); await idle(page, 1500);
await page.screenshot({ path: path.join(outDir, "app_out_of_domain.png"), clip: { x: 0, y: 0, width: 1440, height: 1000 } });
console.log("đã chụp app_out_of_domain.png");
} catch (e) { console.log('BƯỚC 5 LỖI:', String(e.message).slice(0, 200)); } }

// 6. Ảnh -> Ảnh (ảnh mẫu từ gallery)
if (STEPS.has(6)) { try {
await tab(page, "Hình ảnh");
await page.click(".st-key-i2i_use_sample label");
await idle(page, 1500);
await page.click(".st-key-btn_i2i_submit button");
await page.waitForFunction(() => [...document.querySelectorAll("[data-testid=stTabPanel]")].some(e => e.offsetParent && e.innerText.includes("Tìm thấy")), { timeout: 30000, polling: 500 });
await idle(page, 2500);
await shot(page, "app_i2i.png");
} catch (e) { await page.screenshot({ path: path.join(outDir, '_debug_step6.png') }); console.log('BƯỚC 6 LỖI:', String(e.message).slice(0, 200)); } }

// 7. CIR Catalog: gợi ý mẫu, rồi mã sai -> thông báo thân thiện
if (STEPS.has(7)) { try {
await tab(page, "Kết hợp (Catalog)");
await clickText(page, "button", "Áo sơ mi 15970", 0);
await waitText(page, "Tìm thấy"); await idle(page, 2500);
await shot(page, "app_cir_catalog.png");
await typeInto(page, "Mã sản phẩm", "abc999");
await clickText(page, '[data-testid="stFormSubmitButton"] button', "Tìm kiếm", 1).catch(async () => {
  await clickText(page, "button", "Tìm kiếm", 0);
});
await waitText(page, "Không tìm thấy mã sản phẩm"); await idle(page, 1200);
await page.screenshot({ path: path.join(outDir, "app_error_cir_id.png"), clip: { x: 0, y: 0, width: 1440, height: 1000 } });
console.log("đã chụp app_error_cir_id.png");
} catch (e) { console.log('BƯỚC 7 LỖI:', String(e.message).slice(0, 200)); } }

// 8. CIR Upload: ảnh mẫu + câu chỉnh sửa mặc định
if (STEPS.has(8)) { try {
await tab(page, "Kết hợp (Tải lên)");
const cbs = await page.$$('[data-testid="stCheckbox"] label');
for (const c of cbs) {
  const t = await c.evaluate((e) => e.innerText);
  const vis = await c.evaluate((e) => !!e.offsetParent);
  if (vis && t.includes("ảnh mẫu")) { await c.click(); break; }
}
await idle(page, 1000);
await clickText(page, "button", "Tìm kiếm", 0);
await waitText(page, "Ảnh được nhận là"); await idle(page, 2500);
await shot(page, "app_cir_upload.png");
} catch (e) { console.log('BƯỚC 8 LỖI:', String(e.message).slice(0, 200)); } }

// 9. Thanh bên (cấu hình, số lượng kết quả, công tắc log)
if (STEPS.has(9)) { try {
const sb = await page.$('[data-testid="stSidebar"]');
await sb.screenshot({ path: path.join(outDir, "app_sidebar.png") });
console.log("đã chụp app_sidebar.png");
} catch (e) { console.log('BƯỚC 9 LỖI:', String(e.message).slice(0, 200)); } }
await browser.close();

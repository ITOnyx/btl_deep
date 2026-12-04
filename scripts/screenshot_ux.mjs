// Ảnh chụp trước/sau cho Pha 3b (giao diện người dùng), cùng kịch bản ở 1440x900 và 390x844.
// Chỉ chụp màn hình đầu tiên (không fullPage) để so đúng thứ người dùng thấy khi mở trang.
//   before: giao diện Pha 3 (app/main.py cũ, chủ đề tối) — cần chạy riêng bản cũ, xem README phần báo cáo 03b
//   after : giao diện mới (app/main.py hiện tại)
// Chạy: node scripts/screenshot_ux.mjs <node_modules có puppeteer> <thư mục ra> <before|after> <url> [ảnh tải lên]
import { createRequire } from "module";
import fs from "fs";
import path from "path";

const [, , nodeModules, outDir, mode, url, uploadImg] = process.argv;
const require = createRequire(path.join(nodeModules, "noop.js"));
let puppeteer;
try { puppeteer = require("puppeteer"); } catch { puppeteer = require("puppeteer-core"); }
const CHROME = "C:/Program Files/Google/Chrome/Application/chrome.exe";
const QUERY = "ao so mi nam mau xanh";
const VIEWPORTS = {
  desktop: { width: 1440, height: 900, deviceScaleFactor: 1 },
  mobile: { width: 390, height: 844, deviceScaleFactor: 2, isMobile: true, hasTouch: true },
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const waitText = (p, t, timeout = 300000) => /* chờ chữ xuất hiện */
  p.waitForFunction((t) => document.body && document.body.innerText.includes(t), { timeout, polling: 400 }, t);
async function idle(p, extra = 1500) {
  await p.waitForFunction(() => !document.querySelector('[data-testid="stStatusWidget"]'), { timeout: 240000, polling: 300 })
    .catch(() => {});
  await sleep(extra);
}
async function shot(p, name) {
  await p.evaluate(() => window.scrollTo(0, 0)); await sleep(400);
  const f = path.join(outDir, `ux_${mode}_${name}.png`);
  await p.screenshot({ path: f });
  console.log("đã chụp", f);
}
async function typeFresh(p, sel, text) {
  const h = await p.$(sel);
  await h.click({ clickCount: 3 });
  await p.keyboard.down("Control"); await p.keyboard.press("KeyA"); await p.keyboard.up("Control");
  await p.keyboard.press("Backspace");
  await h.type(text, { delay: 10 });
}
async function domClick(p, sel) {
  const ok = await p.evaluate((sel) => { const e = document.querySelector(sel); if (e) { e.scrollIntoView({ block: "center" }); e.click(); } return !!e; }, sel);
  if (!ok) throw new Error(`không thấy ${sel}`);
}
async function clickText(p, sel, text) {
  const ok = await p.evaluate((sel, t) => {
    const e = [...document.querySelectorAll(sel)].find((x) => x.offsetParent && x.innerText && x.innerText.includes(t));
    if (e) { e.scrollIntoView({ block: "center" }); e.click(); }
    return !!e;
  }, sel, text);
  if (!ok) throw new Error(`không thấy ${sel} "${text}"`);
}

const browser = await puppeteer.launch({ executablePath: CHROME, headless: "new", protocolTimeout: 900000 });
for (const [vp, view] of Object.entries(VIEWPORTS)) {
  const p = await browser.newPage();
  await p.setViewport(view);
  await p.goto(url, { waitUntil: "networkidle2", timeout: 120000 });
  try {
    if (mode === "before") {
      await p.waitForSelector('input[aria-label="Mô tả sản phẩm"]', { timeout: 900000 }); await idle(p);
      await shot(p, `home_${vp}`);  // bản cũ mở sẵn thanh bên, kể cả trên điện thoại: giữ nguyên trong ảnh này
      if (vp === "mobile") {  // người dùng phải tự đóng thanh bên mới thấy ô tìm
        await domClick(p, '[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarHeader"] button');
        await sleep(1200);
      }
      await typeFresh(p, 'input[aria-label="Mô tả sản phẩm"]', QUERY); await p.keyboard.press("Enter");
      await waitText(p, "Tìm thấy"); await idle(p, 2500);
      await shot(p, `t2i_${vp}`);
    } else {
      // đợt 03c: thêm cảnh ngoài lĩnh vực, thương hiệu, rỗng sau lọc, sau "Xem thêm", đang gắn ảnh, hộp đổi đã chọn màu,
      // trang kỹ thuật. Ghi số đo bố cục (C3) vào layout_<vp>.json cạnh ảnh chụp.
      const L = {};
      const input = 'input[aria-label="Bạn muốn tìm gì?"]';
      const search = async (q, head) => { await typeFresh(p, input, q); await p.keyboard.press("Enter"); await waitText(p, head); await idle(p, 2500); };
      await p.waitForSelector(input, { timeout: 900000 }); await idle(p);
      await shot(p, `home_${vp}`);
      await search(QUERY, "(bạn gõ: ao so mi nam mau xanh)");
      await shot(p, `t2i_${vp}`);
      L.t2i = await p.evaluate(() => {  // C3: số hàng thẻ trọn vẹn trong màn hình đầu
        const H = window.innerHeight;
        const cs = [...document.querySelectorAll('[class*="st-key-ucard_"]')].map((c) => c.getBoundingClientRect());
        const full = cs.filter((r) => r.top >= 0 && r.bottom <= H);
        const rows = [...new Set(full.map((r) => Math.round(r.top)))];
        const cols = rows.length ? full.filter((r) => Math.round(r.top) === rows[0]).length : 0;
        return { viewport_h: H, cards_fully_visible: full.length, full_rows: rows.length, cols_first_row: cols,
                 first_card_top: cs.length ? Math.round(cs[0].top) : null, card_h: cs.length ? Math.round(cs[0].height) : null,
                 scroll_w: document.documentElement.scrollWidth };
      });
      await domClick(p, '[class*="st-key-uopen_"] button');
      await waitText(p, "Sản phẩm tương tự"); await idle(p, 2500);
      await p.screenshot({ path: path.join(outDir, `ux_after_detail_${vp}.png`) });
      await clickText(p, '[data-testid="stDialog"] button', "Mẫu này nhưng");
      await waitText(p, "Bạn muốn đổi gì?"); await idle(p, 1500);
      await clickText(p, '[class*="st-key-umq_c_"] button', "Đen"); await idle(p, 1500);
      await p.screenshot({ path: path.join(outDir, `ux_after_modify_${vp}.png`) });
      console.log("đã chụp detail, modify", vp);
      await clickText(p, '[class*="st-key-umq_cancel_"] button', "Hủy"); await idle(p, 1500);
      await p.evaluate(() => window.scrollTo(0, 0));
      await search("outfit đi chơi", "Kết quả cho “outfit đi chơi”");
      L.ood_tip = (await p.evaluate(() => document.body.innerText)).includes("Mẹo: thêm loại sản phẩm");
      await shot(p, `ood_${vp}`);
      await search("Aristino", "Kết quả cho “Aristino”");
      L.brand_tip = (await p.evaluate(() => document.body.innerText)).includes("Mẹo: thêm loại sản phẩm");
      await shot(p, `brand_${vp}`);
      // rỗng sau lọc: "váy đầm" + thương hiệu đầu tiên, rồi thử từng màu từ ít đến nhiều tới khi rỗng
      await search("váy đầm", "Kết quả cho “váy đầm”");
      const openF = async (label) => { await clickText(p, '[class*="st-key-u_filters_"] [data-testid="stPopover"] button', label); await sleep(900); };
      const popOpen = () => p.evaluate(() => [...document.querySelectorAll('[data-testid="stPopoverBody"] [data-testid="stButtonGroup"] button')].some((x) => x.offsetParent));
      const clickPop = async (label, value) => {  // hộp lọc có thể tự đóng sau mỗi lần chạy lại: mở lại nếu cần
        if (!(await popOpen())) await openF(label);
        await clickText(p, '[data-testid="stPopoverBody"] [data-testid="stButtonGroup"] button', value); await idle(p, 1500);
      };
      const popBtns = () => p.evaluate(() => [...document.querySelectorAll('[data-testid="stPopoverBody"] [data-testid="stButtonGroup"] button')].filter((x) => x.offsetParent).map((x) => x.innerText.trim()));
      await openF("Thương hiệu"); const brands = await popBtns();
      await clickPop("Thương hiệu", brands[0]);
      await p.keyboard.press("Escape"); await sleep(600);
      await openF("Màu"); const colours = (await popBtns()).reverse();
      await p.keyboard.press("Escape"); await sleep(600);
      L.empty_filter = null;
      for (const c of colours) {
        await clickPop("Màu", c);
        if ((await p.evaluate(() => document.body.innerText)).includes("thử bỏ bớt bộ lọc")) { L.empty_filter = { brand: brands[0], colour: c }; break; }
        await clickPop("Màu", c);
      }
      await p.keyboard.press("Escape"); await sleep(600);
      await shot(p, `empty_filter_${vp}`);
      // sau "Xem thêm"
      await search("áo thun nam", "Kết quả cho “áo thun nam”");
      await clickText(p, "button", "Xem thêm"); await idle(p, 2500);
      await p.evaluate(() => { const c = document.querySelectorAll('[class*="st-key-ucard_"]'); if (c[20]) c[20].scrollIntoView({ block: "start" }); });
      await sleep(800);
      L.after_more_cards = await p.evaluate(() => document.querySelectorAll('[class*="st-key-ucard_"]').length);
      await p.screenshot({ path: path.join(outDir, `ux_after_more_${vp}.png`) });
      if (uploadImg) {
        await p.evaluate(() => window.scrollTo(0, 0));
        await clickText(p, ".st-key-u_img_pop button", "Tìm bằng ảnh"); await sleep(1200);
        const inp = await p.$('[data-testid="stFileUploaderDropzoneInput"]');
        await inp.uploadFile(uploadImg);
        await waitText(p, "Sản phẩm giống ảnh của bạn"); await idle(p, 3000);
        await p.keyboard.press("Escape"); await sleep(800);
        L.i2i = await p.evaluate(() => ({ heads: [...document.querySelectorAll(".u-result-head")].map((e) => e.innerText.trim()),
          tag: (document.querySelector(".st-key-u_img_pop") || {}).innerText || "",
          placeholder: document.querySelector('input[aria-label="Bạn muốn tìm gì?"]').placeholder,
          chips_visible: document.body.innerText.includes("Thử:") }));
        await shot(p, `i2i_${vp}`);
      }
      await p.goto(url.replace(/\/?(\?.*)?$/, "/ky-thuat"), { waitUntil: "networkidle2", timeout: 120000 });
      await waitText(p, "Chế độ kỹ thuật", 300000).catch(() => {}); await idle(p, 4000);
      await shot(p, `ky_thuat_${vp}`);
      fs.writeFileSync(path.join(outDir, `..`, `data`, `ux_after_layout_${vp}.json`), JSON.stringify(L, null, 1), "utf-8");
      console.log(vp, JSON.stringify(L));
    }
  } catch (e) { console.log(vp, "LỖI:", String(e.message).slice(0, 200)); }
  await p.close();
}
await browser.close();

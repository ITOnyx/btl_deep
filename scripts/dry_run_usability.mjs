// Chạy thử khô 6 nhiệm vụ của 03c qua TRANG NGƯỜI DÙNG thật (phần giao diện của kiểm tra khả thi, Pha 3b).
// Làm theo cách ngắn nhất một người thử có thể làm, trên máy tính 1440x900. Không sửa app.
// Cần app chạy trên kho mặc định. Chạy:
//   node scripts/dry_run_usability.mjs <node_modules có puppeteer> <url> <ảnh 15970.jpg> <json ra> [thư mục ảnh chụp]
import { createRequire } from "module";
import fs from "fs";
import path from "path";

const [, , nodeModules, url, img, outJson, shotDir] = process.argv;
const require = createRequire(path.join(nodeModules, "noop.js"));
let puppeteer;
try { puppeteer = require("puppeteer"); } catch { puppeteer = require("puppeteer-core"); }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const R = { url, steps: {} };
const b = await puppeteer.launch({ executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe", headless: "new", protocolTimeout: 900000 });
const p = await b.newPage();
await p.setViewport({ width: 1440, height: 900 });
const body = () => p.evaluate(() => document.body.innerText);
const waitText = (t, ms = 180000) => p.waitForFunction((t) => document.body.innerText.includes(t), { timeout: ms, polling: 300 }, t);
const idle = async (ms = 1500) => {
  await p.waitForFunction(() => !document.querySelector('[data-testid="stStatusWidget"]'), { timeout: 240000, polling: 300 }).catch(() => {});
  await sleep(ms);
};
const shot = async (n) => { if (shotDir) await p.screenshot({ path: path.join(shotDir, `dry_${n}.png`) }); };
const click = async (sel, text) => {
  const ok = await p.evaluate((sel, t) => {
    const e = [...document.querySelectorAll(sel)].find((x) => x.offsetParent && (!t || (x.innerText || "").trim().startsWith(t)));
    if (e) { e.scrollIntoView({ block: "center" }); e.click(); }
    return !!e;
  }, sel, text);
  if (!ok) throw new Error(`không thấy ${sel} "${text || ""}"`);
};
const typeSearch = async (text) => {
  const h = await p.$('input[aria-label="Bạn muốn tìm gì?"]');
  await h.click({ clickCount: 3 });
  await p.keyboard.down("Control"); await p.keyboard.press("KeyA"); await p.keyboard.up("Control");
  await p.keyboard.press("Backspace");
  await h.type(text, { delay: 10 });
  await p.keyboard.press("Enter");
};
const heads = () => p.evaluate(() => [...document.querySelectorAll(".u-result-head")].map((e) => e.innerText.trim()));
// đợt 03c: thẻ gọn (tên là chữ .u-card-name, cả thẻ là nút st-key-uopen_); bộ lọc nằm sau nút nhóm (popover)
const cards = (n) => p.evaluate((n) => [...document.querySelectorAll('[class*="st-key-ucard_"]')].slice(0, n).map((c) => ({
  name: (c.querySelector(".u-card-name") || {}).innerText || "",
  brand: (c.querySelector(".u-brand") || {}).innerText || "" })), n);
const clickIncl = async (sel, text) => {
  const ok = await p.evaluate((sel, t) => {
    const e = [...document.querySelectorAll(sel)].find((x) => x.offsetParent && (x.innerText || "").includes(t));
    if (e) { e.scrollIntoView({ block: "center" }); e.click(); }
    return !!e;
  }, sel, text);
  if (!ok) throw new Error(`không thấy ${sel} chứa "${text}"`);
};
// mở nút nhóm lọc (vd. "Thương hiệu"), đọc các chip trong hộp vừa mở
const openFilter = async (label) => {
  await clickIncl('[class*="st-key-u_filters_"] [data-testid="stPopover"] button', label); await sleep(900);
  return p.evaluate(() => [...document.querySelectorAll('[data-testid="stPopoverBody"] [data-testid="stButtonGroup"] button')]
    .filter((x) => x.offsetParent).map((x) => x.innerText.trim()));
};
const pills = async (label) => { const v = await openFilter(label).catch(() => []); await p.keyboard.press("Escape"); await sleep(500); return v; };
const imageTag = () => p.evaluate(() => (document.querySelector(".st-key-u_img_pop") || {}).innerText || "");
const openFirstCard = async () => { await click('[class*="st-key-uopen_"] button'); await waitText("Sản phẩm tương tự"); await idle(1500); };
// chỉ nút đang hiển thị: nút có help (tooltip) sinh thêm một bản ẩn trong DOM
const history = () => p.evaluate(() => [...document.querySelectorAll('[class*="st-key-uhist_go_"] button')]
  .filter((x) => { const r = x.getBoundingClientRect(); return r.width > 0 && r.height > 0; }).map((x) => x.innerText.trim()));
async function step(name, fn) {
  try { R.steps[name] = await fn(); } catch (e) { R.steps[name] = { error: String(e.message).slice(0, 200) }; }
  console.log(name, JSON.stringify(R.steps[name]));
}

await p.goto(url, { waitUntil: "networkidle2" });
await p.waitForSelector('input[aria-label="Bạn muốn tìm gì?"]', { timeout: 900000 }); await idle();

await step("start", async () => ({ history_visible: (await body()).includes("Tìm gần đây"), tiles_visible: (await body()).includes("Danh mục") }));

await step("NV1", async () => {
  await typeSearch("áo sơ mi nam màu xanh"); await waitText("Kết quả cho “áo sơ mi nam màu xanh”"); await idle(2500);
  const c = await cards(20);
  const okIdx = c.findIndex((x) => /sơ mi/i.test(x.name) && /nam/i.test(x.name) && /xanh/i.test(x.name));
  await openFirstCard(); await shot("nv1");
  const detailOpen = (await body()).includes("Chi tiết sản phẩm");
  await p.keyboard.press("Escape"); await sleep(1200);
  return { cards_shown: c.length, names_with_so_mi_nam_xanh_in_20: c.filter((x) => /sơ mi/i.test(x.name) && /nam/i.test(x.name) && /xanh/i.test(x.name)).length,
           first_rank: okIdx + 1, detail_opened: detailOpen, ok: okIdx >= 0 && detailOpen };
});

await step("NV2", async () => {
  const tilesOnResults = (await body()).includes("Danh mục");
  await click('[class*="st-key-u_home_btn"] button'); await waitText("Danh mục"); await idle();
  await click('[class*="st-key-utile_btn_"] button', "Váy đầm"); await waitText("Kết quả cho “váy đầm”"); await idle(2500);
  const brandPills = await openFilter("Thương hiệu");
  const ivy = brandPills.find((x) => x.startsWith("IVY moda"));
  if (ivy) { await clickIncl('[data-testid="stPopoverBody"] [data-testid="stButtonGroup"] button', "IVY moda"); await idle(2500); }
  await p.keyboard.press("Escape"); await sleep(800);
  const c = await cards(20); await shot("nv2");
  return { tiles_visible_on_results_page: tilesOnResults, via_tile: true, brand_pills: brandPills, ivy_pill: ivy || null,
           cards_after_filter: c.length, all_cards_ivy: c.length > 0 && c.every((x) => x.brand === "IVY moda"),
           ok: !!ivy && c.length > 0 && c.every((x) => x.brand === "IVY moda") };
});

await step("NV3", async () => {
  await clickIncl(".st-key-u_img_pop button", "Tìm bằng ảnh"); await sleep(1200);
  const inp = await p.$('[data-testid="stFileUploaderDropzoneInput"]'); await inp.uploadFile(img);
  await waitText("Sản phẩm giống ảnh của bạn"); await idle(3000);
  await p.keyboard.press("Escape"); await sleep(800); await shot("nv3");
  const t = await body();
  const h = await heads();
  return { heads: h, block_in_store: t.includes("Sản phẩm này có trong kho"),
           block_before_title: h.indexOf("Sản phẩm này có trong kho") >= 0 && h.indexOf("Sản phẩm này có trong kho") < h.findIndex((x) => x.startsWith("Sản phẩm giống ảnh của bạn")),
           image_tag: await imageTag(), ok: t.includes("Sản phẩm này có trong kho") };
});

await step("NV4", async () => {
  // đợt 03c: "Mẫu này nhưng…" chỉ còn ở trang chi tiết -> mở thẻ đầu, bấm "Mẫu này nhưng…", CHỌN "Đen", bấm Tìm
  await openFirstCard();
  await clickIncl('[data-testid="stDialog"] button', "Mẫu này nhưng"); await waitText("Bạn muốn đổi gì?"); await idle(1500);
  const btns = await p.evaluate(() => [...document.querySelectorAll('[class*="st-key-umq_"] button')].map((x) => x.innerText.trim()));
  if (!btns.includes("Đen")) return { buttons: btns, has_den: false, ok: false };
  await clickIncl('[class*="st-key-umq_c_"] button', "Đen"); await idle(1200);
  const selected = await p.evaluate(() => [...document.querySelectorAll('[class*="st-key-umq_c_"] button')]
    .filter((x) => (x.getAttribute("kind") || "").includes("Active") || x.getAttribute("aria-checked") === "true" || x.getAttribute("aria-pressed") === "true")
    .map((x) => x.innerText.trim()));
  await shot("nv4_dialog");
  await clickIncl('[class*="st-key-umq_go_"] button', "Tìm"); await waitText("nhưng màu đen"); await idle(3000);
  const c = await cards(10); await shot("nv4");
  const black = c.filter((x) => /đen/i.test(x.name)).length;
  return { buttons: btns, has_den: true, selected_after_click: selected, heads: await heads(), names_with_den_in_10: black,
           image_tag_after: await imageTag(), ok: black > 0 };
});

await step("NV5", async () => {
  // cách ngắn nhất: gõ ngay khi ảnh của NV3 vẫn còn gắn ở thanh tìm kiếm
  await typeSearch("áo polo Aristino"); await idle(3500);
  const trapHeads = await heads();
  const trap = trapHeads.some((h) => h.startsWith("Giống ảnh của bạn"));
  if (trap) { await click('[class*="st-key-u_img_clear"] button'); await idle(1500); await typeSearch("áo polo Aristino"); }
  await waitText("Kết quả cho “áo polo Aristino”"); await idle(2500);
  const brandPills = await pills("Thương hiệu");
  const tipShown = (await body()).includes("Mẹo: thêm loại sản phẩm");
  const c = await cards(20);
  const idx = c.findIndex((x) => x.brand === "Aristino");
  let href = null;
  if (idx >= 0) {
    await p.evaluate((i) => document.querySelectorAll('[class*="st-key-ucard_"]')[i].querySelector('[class*="st-key-uopen_"] button').click(), idx);
    await waitText("Sản phẩm tương tự"); await idle(1500);
    href = await p.evaluate(() => { const a = [...document.querySelectorAll("a")].find((x) => x.innerText.includes("Xem trên cửa hàng")); return a ? a.href : null; });
    await shot("nv5"); await p.keyboard.press("Escape"); await sleep(1200);
  }
  return { typed_with_image_attached_became_image_plus_text: trap, heads_when_image_attached: trapHeads, type_tip_shown: tipShown,
           aristino_pill: brandPills.find((x) => x.startsWith("Aristino")) || null, first_aristino_card: idx + 1,
           shop_href: href, ok: !!href };
});

await step("NV6", async () => {
  await click('[class*="st-key-u_home_btn"] button'); await waitText("Tìm gần đây"); await idle();
  const h = await history(); await shot("nv6");
  await p.reload({ waitUntil: "networkidle2" });
  await p.waitForSelector('input[aria-label="Bạn muốn tìm gì?"]', { timeout: 300000 }); await idle(2000);
  const afterF5 = (await body()).includes("Tìm gần đây");
  return { history_after_nv1_5: h, nv1_present: h.includes("áo sơ mi nam màu xanh"), history_visible_after_f5: afterF5,
           ok: h.includes("áo sơ mi nam màu xanh") && !afterF5 };
});

// Biến thể của chuỗi NV3 -> NV5: tìm bằng ảnh rồi GÕ câu mới ngay (không qua "Mẫu này nhưng…").
await step("NV3_NV5_go_chu_khi_con_anh", async () => {
  await clickIncl(".st-key-u_img_pop button", "Tìm bằng ảnh"); await sleep(1200);
  const inp = await p.$('[data-testid="stFileUploaderDropzoneInput"]'); await inp.uploadFile(img);
  await waitText("Sản phẩm giống ảnh của bạn"); await idle(3000); await p.keyboard.press("Escape"); await sleep(800);
  const tag = await imageTag();
  const placeholder = await p.evaluate(() => document.querySelector('input[aria-label="Bạn muốn tìm gì?"]').placeholder);
  await typeSearch("áo polo Aristino"); await idle(3500);
  const h1 = await heads(); await shot("nv5_trap");
  await click('[class*="st-key-u_img_clear"] button'); await idle(1500);
  const tagAfter = await imageTag();
  await typeSearch("áo polo Aristino"); await waitText("Kết quả cho “áo polo Aristino”"); await idle(2000);
  return { image_tag_visible: tag.includes("Đang tìm kèm ảnh"), placeholder_with_image: placeholder,
           heads_typed_with_image: h1, became_image_plus_text: h1.some((x) => x.startsWith("Giống ảnh của bạn")),
           tag_gone_after_x: !tagAfter.includes("Đang tìm kèm ảnh"), heads_after_x: await heads(), ok: tag.includes("Đang tìm kèm ảnh") };
});

fs.writeFileSync(outJson, JSON.stringify(R, null, 1), "utf-8");
await b.close();

/**
 * Production smoke test for ARMORFORM.
 *
 * Runs the actual built app in headless Edge / Chrome and walks through the whole user
 * journey: built-in model → opening marks → auto-generated plate → live parameters →
 * hand-drawn openings → GLB export → file import.
 *
 * Usage: npm run test:e2e
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { build, preview } from 'vite';
import { chromium } from 'playwright-core';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const port = 5199;
const baseUrl = `http://127.0.0.1:${port}/`;
const artifactsDir = path.join(root, 'artifacts');
fs.mkdirSync(artifactsDir, { recursive: true });
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'armorform-e2e-'));

function assert(condition, message) {
  if (!condition) throw new Error(`Assertion failed: ${message}`);
}

function browserCandidates() {
  return [
    process.env.ARMOR_E2E_BROWSER,
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ].filter(Boolean);
}

async function launchBrowser() {
  const args = ['--ignore-gpu-blocklist', '--enable-webgl', '--use-angle=swiftshader'];
  for (const candidate of browserCandidates()) {
    if (fs.existsSync(candidate)) {
      return chromium.launch({ executablePath: candidate, headless: true, args });
    }
  }
  for (const channel of ['msedge', 'chrome']) {
    try {
      return await chromium.launch({ channel, headless: true, args });
    } catch {
      /* try the next installed channel */
    }
  }
  throw new Error('No Chromium-based browser found. Set ARMOR_E2E_BROWSER to its executable path.');
}

function normalized(text) {
  return text.replace(/\s+/g, ' ').trim();
}

function parseTriangles(cardText) {
  const match = normalized(cardText).match(/三角面 ([\d,]+)/);
  assert(match, 'result card should show a triangle count');
  return Number(match[1].replace(/,/g, ''));
}

async function waitForTriangleCount(page, predicate, timeout = 15000) {
  await page.waitForFunction(
    (source) => {
      const card = document.querySelector('.result-card-ready');
      if (!card) return false;
      const match = card.innerText.replace(/\s+/g, ' ').match(/三角面 ([\d,]+)/);
      if (!match) return false;
      const n = Number(match[1].replace(/,/g, ''));
      return Function('n', `return (${source})`)(n);
    },
    predicate.toString(),
    { timeout },
  );
  return parseTriangles(await page.locator('.result-card-ready').innerText());
}

function cubicBezier(p0, p1, p2, p3, steps) {
  const out = [];
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const u = 1 - t;
    out.push([
      u * u * u * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t * t * t * p3[0],
      u * u * u * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t * t * t * p3[1],
    ]);
  }
  return out;
}

function sampleDraftingPaths() {
  const neck = [];
  for (let i = 0; i <= 24; i++) {
    const x = -0.084 + (0.168 * i) / 24;
    neck.push([x, 1.533 + 0.007 * (x / 0.084) ** 2]);
  }
  const waist = [];
  for (let i = 0; i <= 28; i++) {
    const x = -0.134 + (0.268 * i) / 28;
    waist.push([x, 1.074 - 0.005 * (1 - (x / 0.134) ** 2)]);
  }
  const right = cubicBezier([0.264, 1.466], [0.267, 1.415], [0.226, 1.365], [0.199, 1.351], 24);
  const left = right.map(([x, y]) => [-x, y]);
  return [neck, left, right, waist];
}

async function main() {
  await build({ root, logLevel: 'warn' });
  const server = await preview({
    root,
    logLevel: 'warn',
    preview: { host: '127.0.0.1', port, strictPort: true },
  });

  const browser = await launchBrowser();
  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    deviceScaleFactor: 1,
    acceptDownloads: true,
  });
  const page = await context.newPage();
  const runtimeErrors = [];
  page.on('pageerror', (error) => runtimeErrors.push(`pageerror: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() === 'error') runtimeErrors.push(`console.error: ${message.text()}`);
  });

  try {
    // 1. Built-in model + example openings -----------------------------------------------
    await page.goto(baseUrl, { waitUntil: 'networkidle' });
    await page.waitForSelector('.model-card', { timeout: 60000 });
    await page.waitForFunction(() => !document.querySelector('.loading-veil'));
    await page.waitForSelector('.opening-row');
    assert((await page.locator('.opening-row').count()) === 4, 'sample should start with four opening marks');
    assert((await page.locator('.target-row').count()) === 4, 'sample should expose four meshes');
    assert(await page.locator('.target-row.is-selected .target-name').innerText() === 'Body', 'Body should be the default target');
    assert(await page.locator('.btn-export').isDisabled(), 'export should stay disabled before generation');
    if ((await page.locator('.toast-close').count()) > 0) await page.locator('.toast-close').click();
    await page.waitForTimeout(250);
    await page.screenshot({ path: path.join(artifactsDir, '01-openings.png') });
    console.log('✓ sample model, targets and four openings');

    // 2. Generate ----------------------------------------------------------------------
    await page.locator('.btn-generate').click();
    await page.waitForSelector('.result-card-ready', { timeout: 20000 });
    const firstTriangles = parseTriangles(await page.locator('.result-card-ready').innerText());
    assert(firstTriangles > 4500 && firstTriangles < 10000, `expected a torso plate of roughly 6–8k triangles, got ${firstTriangles}`);
    assert(!(await page.locator('.btn-export').isDisabled()), 'export should unlock after generation');
    assert((await page.locator('.stage-pill').getAttribute('aria-pressed')) === 'true', 'armour should be visible after generating');
    await page.waitForTimeout(450);
    await page.screenshot({ path: path.join(artifactsDir, '02-armor.png') });
    console.log(`✓ generated torso plate (${firstTriangles.toLocaleString('en-US')} triangles)`);

    // 3. Live thickness / fit / smoothness / material -----------------------------------
    const thickness = page.getByLabel('厚度数值');
    await thickness.fill('10');
    await thickness.press('Enter');
    await page.waitForFunction(() => document.querySelector('.result-stats')?.textContent?.includes('10.0 mm'));
    const fit = page.getByLabel('贴合度数值');
    await fit.fill('50');
    await fit.press('Enter');
    await page.waitForFunction(() => /内壁间隙\s*15\.[78]\s*mm/.test(document.querySelector('.result-stats')?.innerText ?? ''));
    const smoothness = page.getByLabel('表面平滑度数值');
    await smoothness.fill('100');
    await smoothness.press('Enter');
    await page.getByRole('radio', { name: /素钢/ }).click();
    await page.waitForFunction(() => document.querySelector('.result-title')?.textContent?.includes('素钢'));
    const tunedTriangles = parseTriangles(await page.locator('.result-card-ready').innerText());
    assert(tunedTriangles === firstTriangles, 'topology stays the same while only the parameters change');
    const tunedText = normalized(await page.locator('.result-stats').innerText());
    assert(/壁厚 10\.0 mm/.test(tunedText), 'thickness readout should follow the slider input');
    assert(/内壁间隙 15\.[78] mm/.test(tunedText), 'fit readout should follow the slider input');
    assert((await page.locator('.fit-badge').innerText()) === '适中', 'fit tone label should update');
    await page.waitForTimeout(450);
    await page.screenshot({ path: path.join(artifactsDir, '03-parameters.png') });
    console.log('✓ thickness, fit, smoothness and material rebuild the plate live');

    // 4. Compare armour / clay, view switch ----------------------------------------------
    await page.locator('.stage-pill').click();
    assert((await page.locator('.stage-pill').getAttribute('aria-pressed')) === 'false', 'eye pill should hide armour');
    await page.locator('.stage-pill').click();
    await page.locator('.view-tabs button', { hasText: '后视' }).click();
    await page.waitForFunction(() => document.querySelector('.view-tabs button.is-active')?.textContent === '后视');
    await page.locator('.view-tabs button', { hasText: '正视' }).click();
    await page.waitForFunction(() => document.querySelector('.view-tabs button.is-active')?.textContent === '正视');
    console.log('✓ clay comparison and back/front views');

    // 5. Undo / redo ---------------------------------------------------------------------
    await page.locator('.opening-row').last().locator('.opening-icon-button.danger').click();
    await page.waitForFunction(() => document.querySelectorAll('.opening-row').length === 3);
    await page.getByRole('button', { name: '撤销' }).click();
    await page.waitForFunction(() => document.querySelectorAll('.opening-row').length === 4);
    await page.getByRole('button', { name: '重做' }).click();
    await page.waitForFunction(() => document.querySelectorAll('.opening-row').length === 3);
    await page.getByRole('button', { name: '撤销' }).click();
    await page.waitForFunction(() => document.querySelectorAll('.opening-row').length === 4);
    console.log('✓ opening history undo / redo');

    // 6. Create part → add cuts as pen children (Photoshop-style anchors) -----------------
    await page.locator('.opening-actions .text-button', { hasText: '清空全部' }).click();
    await page.waitForFunction(() => document.querySelectorAll('.part-card').length === 0);
    await page.getByRole('button', { name: /创建部件/ }).click();
    await page.waitForSelector('.part-card');
    assert((await page.locator('.part-head-copy strong').innerText()) === '部件 01', 'create-part should add 部件 01');
    assert((await page.locator('.opening-row').count()) === 0, 'new part starts with no child cuts');
    await page.locator('.part-add-cut').first().click();
    await page.waitForSelector('.stage.is-painting');
    await page.waitForTimeout(250);

    const stage = await page.locator('.stage').boundingBox();
    const centerX = stage.x + stage.width / 2;
    const centerY = stage.y + stage.height / 2;
    // Sample frame: normalized model height 1.8 m, ~15% margin, camera target at y=0.9 m.
    const pxPerMetre = stage.height / (2 * 1.035);
    const toScreen = (x, y) => [centerX + x * pxPerMetre, centerY - (y - 0.9) * pxPerMetre];

    const penPaths = [
      [[-0.084, 1.533], [0, 1.54], [0.084, 1.533]],
      [[-0.264, 1.466], [-0.267, 1.415], [-0.226, 1.365], [-0.199, 1.351]],
      [[0.264, 1.466], [0.267, 1.415], [0.226, 1.365], [0.199, 1.351]],
      [[-0.134, 1.074], [0, 1.069], [0.134, 1.074]],
    ];
    for (let index = 0; index < penPaths.length; index++) {
      for (const [x, y] of penPaths[index]) await page.mouse.click(...toScreen(x, y));
      await page.keyboard.press('Enter');
      await page.waitForFunction((count) => document.querySelectorAll('.opening-row').length === count, index + 1, { timeout: 15000 });
    }
    const autoCutColours = await page.locator('.part-cut-row .opening-swatch').evaluateAll((els) => els.map((el) => getComputedStyle(el).backgroundColor));
    assert(new Set(autoCutColours).size === 4, 'child cuts should receive different automatic colours');
    await page.waitForTimeout(400);
    await page.screenshot({ path: path.join(artifactsDir, '04-drawing.png') });
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => !document.querySelector('.stage.is-painting'));
    await page.waitForSelector('.result-card-ready', { timeout: 15000 });
    const handDrawnTriangles = parseTriangles(await page.locator('.result-card-ready').innerText());
    assert(
      handDrawnTriangles > 4500 && handDrawnTriangles < 10000,
      `pen-drawn torso plate should remain roughly 6–8k triangles, got ${handDrawnTriangles} (possible flood-fill leak)`,
    );
    await page.getByRole('radio', { name: /古铜/ }).click();
    await page.waitForFunction(() => document.querySelector('.result-title')?.textContent?.includes('古铜'));
    await page.waitForTimeout(400);
    await page.screenshot({ path: path.join(artifactsDir, '05-hand-drawn-armor.png') });
    console.log(`✓ created part 01 → four pen-click cuts → ${handDrawnTriangles.toLocaleString('en-US')} triangle plate`);

    // 7. Export GLB ----------------------------------------------------------------------
    const [download] = await Promise.all([
      page.waitForEvent('download', { timeout: 30000 }),
      page.locator('.btn-export').click(),
    ]);
    const suggested = download.suggestedFilename();
    assert(suggested.endsWith('.glb') && suggested.includes('甲构_甲片'), `unexpected download name: ${suggested}`);
    const glbPath = path.join(tmpDir, 'exported-plate.glb');
    await download.saveAs(glbPath);
    const glb = fs.readFileSync(glbPath);
    assert(glb.toString('ascii', 0, 4) === 'glTF', 'export must be a binary glTF');
    assert(glb.readUInt32LE(4) === 2, 'export must be glTF 2.0');
    const jsonLength = glb.readUInt32LE(12);
    const gltf = JSON.parse(glb.subarray(20, 20 + jsonLength).toString('utf8'));
    assert(gltf.nodes?.some((node) => node.name === 'Cuirass_Armor'), 'exported GLB should contain the armour node');
    assert(gltf.materials?.length === 2, 'export should keep outer metal and inner liner materials');
    assert(gltf.meshes?.[0]?.primitives?.length === 2, 'exported mesh should have two material groups');
    const armorNode = gltf.nodes.find((node) => node.name === 'Cuirass_Armor');
    assert(armorNode?.extras?.generator === 'ARMORFORM', 'export should carry generator metadata');
    assert(gltf.materials.some((material) => /bronze_outer/.test(material.name)), 'material choice should be reflected in the export');
    console.log(`✓ exported GLB verified (${suggested}, ${(glb.length / 1024).toFixed(0)} KiB)`);

    // 8. Guide dialog --------------------------------------------------------------------
    await page.locator('.topbar-link').click();
    await page.waitForSelector('.help-dialog');
    assert(normalized(await page.locator('.help-dialog').innerText()).includes('打甲指南'), 'guide dialog should open');
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => !document.querySelector('.help-dialog'));
    console.log('✓ guide dialog and Escape handling');

    // 9. Import a local model via the file input -----------------------------------------
    await page.locator('input[type=file]').setInputFiles(path.join(root, 'public/sample/human-base.glb'));
    await page.waitForFunction(
      () => document.querySelector('.model-name-row strong')?.textContent === 'human-base' && !document.querySelector('.loading-veil'),
      null,
      { timeout: 60000 },
    );
    assert((await page.locator('.opening-row').count()) === 0, 'fresh import should start without marks');
    assert((await page.locator('.part-card').count()) === 0, 'fresh import should start without armour parts');
    assert((await page.locator('.target-row').count()) === 4, 'imported GLB should list its four meshes');
    await page.locator('.btn-generate').click();
    await page.waitForSelector('.result-card-error');
    assert(normalized(await page.locator('.result-card-error').innerText()).includes('先创建部件并给它添加至少一条切割线'), 'generating without openings should explain what to do');
    console.log('✓ local GLB import, empty-marks guidance');

    // 10. Pen tool: click-drag handles, symmetry pair under one part, flip off/on ----------
    await page.getByRole('button', { name: /创建部件/ }).click();
    await page.waitForSelector('.part-card');
    await page.locator('.part-add-cut').first().click();
    await page.waitForSelector('.stage.is-painting');
    assert(await page.getByLabel('两端自动延伸至外轮廓').isChecked(), 'auto-extend should be enabled by default');
    assert(!(await page.getByLabel('左右对称（X）').isChecked()), 'symmetry should be off by default');
    await page.getByLabel('左右对称（X）').check();
    const smoothStart = toScreen(-0.14, 1.28);
    await page.mouse.move(smoothStart[0], smoothStart[1]);
    await page.mouse.down();
    await page.mouse.move(smoothStart[0] + 26, smoothStart[1] - 20, { steps: 5 });
    await page.mouse.up();
    await page.mouse.click(...toScreen(-0.04, 1.3));
    await page.waitForTimeout(200);
    await page.screenshot({ path: path.join(artifactsDir, '06-pen-symmetry.png') });
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.querySelectorAll('.opening-row').length === 2, null, { timeout: 15000 });
    assert((await page.locator('.part-card').count()) === 1, 'mirrored pair must stay under the same part');
    const pairColours = await page.locator('.part-cut-row .opening-swatch').evaluateAll((els) => els.map((el) => getComputedStyle(el).backgroundColor));
    assert(new Set(pairColours).size === 2, 'auto colours should differ for the two child cuts');
    const flip = page.locator('.flip-button').first();
    assert((await flip.getAttribute('aria-pressed')) === 'false', 'flip should start off');
    await flip.click();
    assert((await flip.getAttribute('aria-pressed')) === 'true', 'flip button should toggle the kept side');
    await flip.click();
    assert((await flip.getAttribute('aria-pressed')) === 'false', 'flip button should toggle back');
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => !document.querySelector('.stage.is-painting'));
    await page.locator('.btn-generate').click();
    await page.waitForSelector('.result-card-ready', { timeout: 15000 });
    console.log('✓ pen tool: click-drag handles, symmetry pair under one part, flip on/off, regenerated');

    // 11. Explicit parts: a closed pen loop makes a second independent armour node ---------
    await page.getByRole('button', { name: /创建部件/ }).click();
    await page.waitForFunction(() => document.querySelectorAll('.part-card').length === 2);
    await page.locator('.part-add-cut').nth(1).click();
    await page.waitForSelector('.stage.is-painting');
    await page.getByLabel('左右对称（X）').uncheck();
    const triangle = [
      [0.05, 1.25],
      [0.12, 1.25],
      [0.09, 1.18],
    ];
    for (const [x, y] of triangle) await page.mouse.click(...toScreen(x, y));
    await page.mouse.click(...toScreen(triangle[0][0], triangle[0][1]));
    await page.waitForFunction(() => document.querySelectorAll('.opening-row').length === 3, null, { timeout: 15000 });
    await page.waitForFunction(() => (document.querySelector('.result-top')?.textContent ?? '').includes('2 个部件已生成'), null, { timeout: 30000 });
    assert((await page.locator('.result-part').count()) === 2, 'two result part chips expected');
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => !document.querySelector('.stage.is-painting'));
    await page.waitForTimeout(300);
    await page.screenshot({ path: path.join(artifactsDir, '07-pen-multi-part.png') });
    // Cover mode on part 02: lift it over part 01 with an adjustable smooth transition.
    const coverPanel = page.locator('.cover-panel');
    assert((await coverPanel.locator('select').evaluate((el) => el.selectedOptions[0]?.textContent ?? '')).includes('部件 02'), 'cover panel should follow the active part');
    const coverToggle = coverPanel.locator('.cover-toggle input');
    assert(!(await coverToggle.isChecked()), 'cover mode should start disabled');
    await coverToggle.check();
    await page.waitForFunction(() => document.querySelectorAll('.result-part-cover').length === 1);
    const liftSlider = page.getByLabel('部件 02覆盖抬升');
    const transitionSlider = page.getByLabel('部件 02覆盖过渡宽度');
    assert((await liftSlider.inputValue()) === '8' && (await transitionSlider.inputValue()) === '16', 'cover parameters should have defaults');
    await liftSlider.focus();
    await page.keyboard.press('ArrowRight');
    await page.keyboard.press('ArrowRight');
    await transitionSlider.focus();
    await page.keyboard.press('ArrowRight');
    await page.waitForTimeout(600);
    assert((await liftSlider.inputValue()) === '9' && (await transitionSlider.inputValue()) === '17', 'cover sliders should update');
    await page.screenshot({ path: path.join(artifactsDir, '08-cover-layer.png') });
    console.log('✓ cover: part 02 toggled above part 01, lift 9 mm and transition 17 mm adjustable');
    // Per-part forging parameters: change part 02, switch to part 01 and verify it stays default.
    const thicknessInput = page.getByLabel('厚度数值');
    const fitInput = page.getByLabel('贴合度数值');
    const smoothnessInput = page.getByLabel('表面平滑度数值');
    await thicknessInput.fill('8');
    await thicknessInput.press('Enter');
    await fitInput.fill('60');
    await fitInput.press('Enter');
    await smoothnessInput.fill('30');
    await smoothnessInput.press('Enter');
    const bendInput = page.getByLabel('弯曲度数值');
    const straightenInput = page.getByLabel('平直度数值');
    const spherizeInput = page.getByLabel('球形化数值');
    const fullSmoothInput = page.getByLabel('完全平滑数值');
    const boundaryStraightInput = page.getByLabel('边界平直数值');
    await bendInput.fill('35');
    await bendInput.press('Enter');
    await straightenInput.fill('40');
    await straightenInput.press('Enter');
    await spherizeInput.fill('50');
    await spherizeInput.press('Enter');
    await fullSmoothInput.fill('70');
    await fullSmoothInput.press('Enter');
    await boundaryStraightInput.fill('55');
    await boundaryStraightInput.press('Enter');
    await page.waitForFunction(() => (document.querySelector('.result-stats')?.textContent ?? '').includes('8.0 mm'));
    const forgeSelect = page.getByLabel('锻造参数所属部件');
    await forgeSelect.selectOption({ index: 0 });
    await page.waitForFunction(() => document.querySelector('input[aria-label="厚度数值"]')?.value === '6.0');
    assert((await fitInput.inputValue()) === '84' && (await smoothnessInput.inputValue()) === '52', 'part 01 should keep its own forging parameters');
    assert((await bendInput.inputValue()) === '0' && (await straightenInput.inputValue()) === '0' && (await spherizeInput.inputValue()) === '0', 'part 01 should keep its own shape morphs');
    assert((await fullSmoothInput.inputValue()) === '0', 'part 01 should keep its own full-smooth value');
    assert((await boundaryStraightInput.inputValue()) === '0', 'part 01 should keep its own boundary-straight value');
    await forgeSelect.selectOption({ index: 1 });
    await page.waitForFunction(() => document.querySelector('input[aria-label="厚度数值"]')?.value === '8.0');
    assert((await fitInput.inputValue()) === '60' && (await smoothnessInput.inputValue()) === '30', 'part 02 should keep its own forging parameters');
    assert((await bendInput.inputValue()) === '35' && (await straightenInput.inputValue()) === '40' && (await spherizeInput.inputValue()) === '50', 'part 02 should keep its own shape morphs');
    assert((await fullSmoothInput.inputValue()) === '70', 'part 02 should keep its own full-smooth value');
    assert((await boundaryStraightInput.inputValue()) === '55', 'part 02 should keep its own boundary-straight value');
    console.log('✓ per-part parameters: part 02 = 8 mm / 60% / 30% + bend 35 / straighten 40 / spherize 50 / fullSmooth 70 / boundaryStraight 55, part 01 stays default');
    const [partDownload] = await Promise.all([
      page.waitForEvent('download', { timeout: 30000 }),
      page.locator('.btn-export').click(),
    ]);
    const partGlbPath = path.join(tmpDir, 'pen-parts.glb');
    await partDownload.saveAs(partGlbPath);
    const partGlb = fs.readFileSync(partGlbPath);
    const partJsonLength = partGlb.readUInt32LE(12);
    const partGltf = JSON.parse(partGlb.subarray(20, 20 + partJsonLength).toString('utf8'));
    const partNodes = (partGltf.nodes ?? []).filter((node) => node.mesh !== undefined);
    assert(partNodes.length === 2, `two parts should export two armour nodes, got ${partNodes.length}`);
    assert(partNodes.every((node) => /^ArmorPart_\d+$/.test(node.name)), 'multi-part nodes should carry ArmorPart names');
    assert(partNodes.some((node) => node.extras?.part?.name === '部件 01') && partNodes.some((node) => node.extras?.part?.name === '部件 02'), 'exported nodes should carry part metadata');
    const coverNode = partNodes.find((node) => node.extras?.part?.name === '部件 02');
    assert(coverNode?.extras?.part?.cover === true, 'cover flag should be exported on part 02');
    assert(Number(coverNode?.extras?.part?.coverTransitionMm) === 17, 'exported transition width should follow the slider');
    assert(Number(coverNode?.extras?.part?.coverLiftMm) >= 9, 'exported effective lift should follow the slider');
    const partOneNode = partNodes.find((node) => node.extras?.part?.name === '部件 01');
    assert(partOneNode?.extras?.parameters?.thicknessMm === 6 && partOneNode?.extras?.parameters?.fit === 84 && partOneNode?.extras?.parameters?.smoothness === 52, 'part 01 export should keep its own forging parameters');
    assert(coverNode?.extras?.parameters?.thicknessMm === 8 && coverNode?.extras?.parameters?.fit === 60 && coverNode?.extras?.parameters?.smoothness === 30, 'part 02 export should carry its own forging parameters');
    assert(partOneNode?.extras?.parameters?.bend === 0 && partOneNode?.extras?.parameters?.straighten === 0 && partOneNode?.extras?.parameters?.spherize === 0, 'part 01 export should keep its own shape morph defaults');
    assert(coverNode?.extras?.parameters?.bend === 35 && coverNode?.extras?.parameters?.straighten === 40 && coverNode?.extras?.parameters?.spherize === 50, 'part 02 export should carry its own shape morphs');
    assert(partOneNode?.extras?.parameters?.fullSmooth === 0 && coverNode?.extras?.parameters?.fullSmooth === 70, 'full-smooth value should be per-part and exported');
    assert(partOneNode?.extras?.parameters?.boundaryStraight === 0 && coverNode?.extras?.parameters?.boundaryStraight === 55, 'boundary-straight value should be per-part and exported');
    assert((partGltf.materials?.length ?? 0) === 2, 'both parts should share outer/liner materials');
    console.log('✓ explicit parts: closed pen loop → part 02 → two independent armour nodes exported');

    assert(runtimeErrors.length === 0, `browser reported errors:\n${runtimeErrors.join('\n')}`);
    console.log('\nE2E smoke test passed.');
  } finally {
    await context.close();
    await browser.close();
    await new Promise((resolve) => server.httpServer.close(resolve));
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error('\nE2E smoke test FAILED.');
  console.error(error);
  process.exitCode = 1;
});

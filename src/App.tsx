import {
  useCallback,
  useEffect,
  useMemo,
  useReducer,
  useRef,
  useState,
  type CSSProperties,
  type ChangeEvent,
} from 'react';
import {
  AlertTriangle,
  Box,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  Crosshair,
  Download,
  Eraser,
  Eye,
  EyeOff,
  FileBox,
  FlipVertical2,
  Hammer,
  Info,
  LoaderCircle,
  Lock,
  MousePointer2,
  PenLine,
  Plus,
  Redo2,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Trash2,
  Undo2,
  Upload,
  X,
} from 'lucide-react';
import { ArmorEngine } from './engine/ArmorEngine';
import { openingFromBezierSegments } from './engine/cutting';
import { ARMOR_MATERIALS, ARMOR_MATERIAL_ORDER } from './engine/materials';
import { createSampleOpenings } from './sample';
import { BRUSH_PALETTE } from './brushPalette';
import type {
  AppMode,
  ArmorMaterialKey,
  ArmorPart,
  ArmorParams,
  ArmorStats,
  BezierSegment2D,
  ModelInfo,
  Opening,
  RegionError,
  SeedPoint,
  TargetInfo,
  ViewName,
} from './types';
import { BrandMark } from './ui/BrandMark';
import { HelpDialog } from './ui/HelpDialog';
import { ParamSlider } from './ui/ParamSlider';
import { SectionSchematic } from './ui/SectionSchematic';

const DEFAULT_FORGE = {
  thicknessMm: 6,
  fit: 84,
  smoothness: 52,
  bend: 0,
  straighten: 0,
  spherize: 0,
  fullSmooth: 0,
  boundaryStraight: 0,
};
const DEFAULT_PARAMS: ArmorParams = { ...DEFAULT_FORGE, material: 'bronze' };
const DEFAULT_COVER_LIFT_MM = 8;
const DEFAULT_COVER_TRANSITION_MM = 16;

type ToastTone = 'info' | 'success' | 'warn';
interface ToastState {
  message: string;
  tone: ToastTone;
}

interface PartHistory {
  present: ArmorPart[];
  past: ArmorPart[][];
  future: ArmorPart[][];
}

type PartAction =
  | { type: 'createPart'; part: ArmorPart }
  | { type: 'removePart'; partId: string }
  | { type: 'addOpenings'; partId: string; strokes: BezierSegment2D[][] }
  | { type: 'setPartSeed'; partId: string; seed: SeedPoint | null }
  | { type: 'removeOpening'; partId: string; openingId: string }
  | { type: 'toggleOpening'; partId: string; openingId: string }
  | { type: 'flipOpening'; partId: string; openingId: string }
  | {
      type: 'updatePartForge';
      partId: string;
      patch: Partial<
        Pick<
          ArmorPart,
          | 'thicknessMm'
          | 'fit'
          | 'smoothness'
          | 'bend'
          | 'straighten'
          | 'spherize'
          | 'fullSmooth'
          | 'boundaryStraight'
        >
      >;
    }
  | {
      type: 'updatePartCover';
      partId: string;
      patch: Partial<Pick<ArmorPart, 'cover' | 'coverLiftMm' | 'coverTransitionMm'>>;
    }
  | { type: 'clear' }
  | { type: 'replace'; parts: ArmorPart[] }
  | { type: 'reset'; parts: ArmorPart[] }
  | { type: 'undo' }
  | { type: 'redo' };

const MAX_HISTORY = 40;

function withHistory(state: PartHistory, next: ArmorPart[]): PartHistory {
  const past = [...state.past, state.present];
  if (past.length > MAX_HISTORY) past.shift();
  return { present: next, past, future: [] };
}

function mapPart(
  parts: ArmorPart[],
  partId: string,
  update: (part: ArmorPart) => ArmorPart,
): ArmorPart[] {
  return parts.map((part) => (part.id === partId ? update(part) : part));
}

function partsReducer(state: PartHistory, action: PartAction): PartHistory {
  switch (action.type) {
    case 'createPart':
      return withHistory(state, [...state.present, action.part]);
    case 'removePart':
      return withHistory(
        state,
        state.present.filter((part) => part.id !== action.partId),
      );
    case 'addOpenings': {
      if (!state.present.some((part) => part.id === action.partId)) return state;
      if (action.strokes.length === 0) return state;
      const offset = state.present.reduce((count, part) => count + part.openings.length, 0);
      // Colours identify individual cut lines automatically; the parent part is the
      // explicit hierarchy node, never inferred from colour.
      const additions = action.strokes.map((segments, index) =>
        openingFromBezierSegments(
          segments,
          BRUSH_PALETTE[(offset + index) % BRUSH_PALETTE.length].color,
          newId(),
        ),
      );
      return withHistory(
        state,
        mapPart(state.present, action.partId, (part) => ({
          ...part,
          openings: [...part.openings, ...additions],
        })),
      );
    }
    case 'setPartSeed':
      return withHistory(
        state,
        mapPart(state.present, action.partId, (part) => ({ ...part, seed: action.seed })),
      );
    case 'removeOpening':
      return withHistory(
        state,
        mapPart(state.present, action.partId, (part) => ({
          ...part,
          openings: part.openings.filter((opening) => opening.id !== action.openingId),
        })),
      );
    case 'toggleOpening':
      return withHistory(
        state,
        mapPart(state.present, action.partId, (part) => ({
          ...part,
          openings: part.openings.map((opening) =>
            opening.id === action.openingId ? { ...opening, enabled: !opening.enabled } : opening,
          ),
        })),
      );
    case 'flipOpening':
      return withHistory(
        state,
        mapPart(state.present, action.partId, (part) => ({
          ...part,
          openings: part.openings.map((opening) =>
            opening.id === action.openingId ? { ...opening, flip: !opening.flip } : opening,
          ),
        })),
      );
    case 'updatePartForge':
      return withHistory(
        state,
        mapPart(state.present, action.partId, (part) => ({ ...part, ...action.patch })),
      );
    case 'updatePartCover':
      return withHistory(
        state,
        mapPart(state.present, action.partId, (part) => ({ ...part, ...action.patch })),
      );
    case 'clear':
      if (state.present.length === 0) return state;
      return withHistory(state, []);
    case 'replace':
      return withHistory(state, action.parts);
    case 'reset':
      return { present: action.parts, past: [], future: [] };
    case 'undo': {
      if (state.past.length === 0) return state;
      return {
        present: state.past[state.past.length - 1],
        past: state.past.slice(0, -1),
        future: [state.present, ...state.future],
      };
    }
    case 'redo': {
      if (state.future.length === 0) return state;
      return {
        present: state.future[0],
        past: [...state.past, state.present],
        future: state.future.slice(1),
      };
    }
    default:
      return state;
  }
}

const INITIAL_HISTORY: PartHistory = { present: [], past: [], future: [] };

const VIEW_LABELS: Record<ViewName, { zh: string; en: string }> = {
  front: { zh: '正视', en: 'FRONT ELEVATION' },
  back: { zh: '后视', en: 'BACK ELEVATION' },
  side: { zh: '侧视', en: 'SIDE ELEVATION' },
  free: { zh: '自由', en: 'THREE-QUARTER VIEW' },
};

const VIEW_BUTTONS: { id: ViewName; label: string }[] = [
  { id: 'free', label: '自由' },
  { id: 'front', label: '正视' },
  { id: 'back', label: '后视' },
  { id: 'side', label: '侧视' },
];

const FILE_ACCEPT = '.glb,.gltf,.obj,.stl,.fbx,.bin,.png,.jpg,.jpeg,.webp,.mtl,.ktx2';

function newId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `op-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

function formatInt(value: number): string {
  return new Intl.NumberFormat('en-US').format(Math.round(value));
}

function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  return String(error);
}

function friendlyImportError(error: unknown, fileName: string): string {
  const detail = errorMessage(error);
  // Engine-level messages are already written for people.
  if (/[\u3400-\u9fff]/.test(detail)) return detail;
  const ext = fileName.split('.').pop()?.toLowerCase() ?? '';
  if (ext === 'gltf') return 'GLTF 解析失败。带外部资源的 GLTF，请把 .bin 和贴图文件一并选择。';
  if (ext === 'glb') return 'GLB 解析失败，请确认文件完整、没有损坏。';
  if (ext === 'obj') return 'OBJ 解析失败，请确认文件内容完整。';
  if (ext === 'stl') return 'STL 解析失败，请确认它是有效的 STL 网格。';
  if (ext === 'fbx') return 'FBX 解析失败，可尝试在建模软件中另存为 GLB 后再导入。';
  return '无法解析这个模型文件。';
}

function StepHeading({
  index,
  title,
  subtitle,
  complete,
}: {
  index: string;
  title: string;
  subtitle: string;
  complete?: boolean;
}) {
  return (
    <div className="step-heading">
      <span className={`step-index ${complete ? 'is-complete' : ''}`}>
        {complete ? <Check size={13} strokeWidth={2.5} /> : index}
      </span>
      <div className="step-copy">
        <h2>{title}</h2>
        <p>{subtitle}</p>
      </div>
    </div>
  );
}

function makeSamplePart(): ArmorPart {
  return {
    id: newId(),
    name: '示例部件',
    openings: createSampleOpenings(),
    seed: null,
    cover: false,
    coverLiftMm: DEFAULT_COVER_LIFT_MM,
    coverTransitionMm: DEFAULT_COVER_TRANSITION_MM,
    ...DEFAULT_FORGE,
  };
}

export default function App() {
  const viewportRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<ArmorEngine | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const activePartIdRef = useRef<string | null>(null);
  const partNumberRef = useRef(1);
  const toastTimerRef = useRef<number | null>(null);
  const loadFilesRef = useRef<(files: File[]) => void>(() => undefined);

  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [targetId, setTargetId] = useState('');
  const [history, dispatch] = useReducer(partsReducer, INITIAL_HISTORY);
  const [activePartId, setActivePartId] = useState<string | null>(null);
  const [material, setMaterial] = useState<ArmorMaterialKey>('bronze');
  const [mode, setMode] = useState<AppMode>('browse');
  const [symmetryX, setSymmetryX] = useState(false);
  const [autoExtend, setAutoExtend] = useState(true);
  const [view, setView] = useState<ViewName>('front');
  const [ready, setReady] = useState(false);
  const [loading, setLoading] = useState<string | null>('正在准备工坊…');
  const [hasArmor, setHasArmor] = useState(false);
  const [armorStats, setArmorStats] = useState<ArmorStats | null>(null);
  const [armorError, setArmorError] = useState<RegionError | null>(null);
  const [armorVisible, setArmorVisible] = useState(true);
  const [regenNonce, setRegenNonce] = useState(0);
  const [helpOpen, setHelpOpen] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [toast, setToast] = useState<ToastState | null>(null);
  const [fatalError, setFatalError] = useState<string | null>(null);

  const parts = history.present;
  const openings = useMemo(
    () => parts.flatMap((part) => part.openings),
    [parts],
  );
  const activePart = parts.find((part) => part.id === activePartId) ?? null;
  const activeSeed = activePart?.seed ?? null;
  const selectedTarget = modelInfo?.meshes.find((item) => item.id === targetId) ?? null;
  const canLoadExample = !!modelInfo?.isSample && selectedTarget?.name === 'Body';
  const hasOpenings = openings.length > 0;
  const allOpeningsDisabled = hasOpenings && openings.every((o) => !o.enabled);
  const activeForge = activePart
    ? {
        thicknessMm: activePart.thicknessMm,
        fit: activePart.fit,
        smoothness: activePart.smoothness,
        bend: activePart.bend,
        straighten: activePart.straighten,
        spherize: activePart.spherize,
        fullSmooth: activePart.fullSmooth,
        boundaryStraight: activePart.boundaryStraight,
      }
    : { ...DEFAULT_FORGE };
  const params: ArmorParams = { ...activeForge, material };
  const materialPreset = ARMOR_MATERIALS[material];
  const activeArmorPart =
    armorStats?.parts.find((part) => part.id === activePartId) ?? armorStats?.parts[0] ?? null;
  activePartIdRef.current = activePartId;

  const showToast = useCallback((message: string, tone: ToastTone = 'info') => {
    setToast({ message, tone });
    if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => {
      setToast(null);
      toastTimerRef.current = null;
    }, 4200);
  }, []);

  useEffect(
    () => () => {
      if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    },
    [],
  );

  // -------------------------------------------------------------------------
  // Engine lifecycle and built-in sample
  // -------------------------------------------------------------------------

  useEffect(() => {
    const host = viewportRef.current;
    if (!host) return;

    let engine: ArmorEngine;
    try {
      engine = new ArmorEngine(host, {
        onStrokeEnd: (strokes: BezierSegment2D[][]) => {
          const partId = activePartIdRef.current;
          if (!partId) return;
          dispatch({ type: 'addOpenings', partId, strokes });
        },
        onSeedPick: (nextSeed) => {
          const partId = activePartIdRef.current;
          if (!partId) return;
          dispatch({ type: 'setPartSeed', partId, seed: nextSeed });
          showToast('当前部件的填充起点已更新', 'info');
        },
        onViewChange: (nextView) => setView(nextView),
        onExitPaint: () => setMode('browse'),
      });
    } catch (error) {
      console.error(error);
      setLoading(null);
      setFatalError('当前浏览器无法初始化 WebGL。请开启硬件加速，或换用最新版 Edge / Chrome 后重试。');
      return;
    }
    engineRef.current = engine;
    if (import.meta.env.DEV) {
      (window as unknown as { __armorEngine?: ArmorEngine }).__armorEngine = engine;
    }
    let cancelled = false;

    (async () => {
      try {
        setLoading('正在载入示例素模…');
        const info = await engine.loadSample();
        if (cancelled) return;
        const samplePart = makeSamplePart();
        setModelInfo(info);
        setTargetId(info.defaultTargetId);
        dispatch({ type: 'reset', parts: [samplePart] });
        setActivePartId(samplePart.id);
        setHasArmor(false);
        setArmorStats(null);
        setArmorError(null);
        setView('front');
        setReady(true);
        setLoading(null);
        showToast('示例素模与四条贝塞尔切割线已备好，点击「生成铠甲」查看结果', 'info');
      } catch (error) {
        if (cancelled) return;
        console.error(error);
        setLoading(null);
        setReady(false);
        showToast(`示例素模载入失败：${errorMessage(error)}`, 'warn');
      }
    })();

    return () => {
      cancelled = true;
      engineRef.current = null;
      engine.dispose();
    };
  }, [showToast]);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || !ready) return;
    engine.syncOpenings(openings);
  }, [openings, ready]);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    engine.setSeedMarker(ready ? activeSeed : null);
  }, [activeSeed, ready]);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || !ready) return;
    engine.setPaintMode(mode === 'paint');
  }, [mode, ready]);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || !ready) return;
    engine.setSymmetryX(symmetryX);
  }, [symmetryX, ready]);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || !ready) return;
    engine.setArmorVisible(armorVisible);
  }, [armorVisible, ready]);

  // Live rebuild: every parameter, opening, seed, or target change re-evaluates the shell.
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || !ready) return;
    if (!hasArmor) {
      engine.clearArmor();
      setArmorStats(null);
      setArmorError(null);
      return;
    }
    const result = engine.generateArmor(parts, material, { autoExtend });
    if (result.ok) {
      setArmorStats(result.stats);
      setArmorError(null);
    } else {
      setArmorStats(null);
      setArmorError(result.error);
    }
  }, [parts, material, hasArmor, ready, targetId, regenNonce, autoExtend]);

  useEffect(() => {
    if (activePartId && parts.some((part) => part.id === activePartId)) return;
    if (activePartId) setActivePartId(parts[0]?.id ?? null);
    if (!parts.length && mode === 'paint') setMode('browse');
  }, [parts, activePartId, mode]);

  // -------------------------------------------------------------------------
  // Actions
  // -------------------------------------------------------------------------

  const handleGenerate = useCallback(() => {
    if (!ready) return;
    if (mode === 'paint') setMode('browse');
    setArmorVisible(true);
    if (hasArmor) setRegenNonce((n) => n + 1);
    else setHasArmor(true);
  }, [ready, mode, hasArmor]);

  const handleForgeChange = (
    patch: Partial<
      Pick<
        ArmorPart,
        | 'thicknessMm'
        | 'fit'
        | 'smoothness'
        | 'bend'
        | 'straighten'
        | 'spherize'
        | 'fullSmooth'
        | 'boundaryStraight'
      >
    >,
  ) => {
    if (!activePart) return;
    dispatch({ type: 'updatePartForge', partId: activePart.id, patch });
  };

  const handleResetForge = () => {
    if (activePart) {
      dispatch({ type: 'updatePartForge', partId: activePart.id, patch: { ...DEFAULT_FORGE } });
    }
    setMaterial(DEFAULT_PARAMS.material);
  };

  const handleModeChange = (nextMode: AppMode) => {
    if (!ready) return;
    if (nextMode === 'paint' && !activePartIdRef.current) {
      showToast('先在「02 创建部件与切线」里创建或选中一个部件，再给它添加切线。', 'warn');
      return;
    }
    setMode(nextMode);
  };

  const handleCreatePart = () => {
    if (!ready) return;
    if (mode === 'paint') engineRef.current?.cancelPenDraft();
    const number = partNumberRef.current;
    partNumberRef.current += 1;
    const part: ArmorPart = {
      id: newId(),
      name: `部件 ${String(number).padStart(2, '0')}`,
      openings: [],
      seed: null,
      cover: false,
      coverLiftMm: DEFAULT_COVER_LIFT_MM,
      coverTransitionMm: DEFAULT_COVER_TRANSITION_MM,
      ...DEFAULT_FORGE,
    };
    dispatch({ type: 'createPart', part });
    setActivePartId(part.id);
    showToast(`已创建「${part.name}」。点它的「添加切线」，用钢笔工具画切割线。`, 'info');
  };

  const handleAddCut = (partId: string) => {
    if (!ready) return;
    if (mode === 'paint' && activePartId !== partId) engineRef.current?.cancelPenDraft();
    setActivePartId(partId);
    if (mode !== 'paint') setMode('paint');
  };

  const handleSelectPart = (partId: string) => {
    if (!ready || activePartId === partId) return;
    if (mode === 'paint') engineRef.current?.cancelPenDraft();
    setActivePartId(partId);
  };

  const handleDeletePart = (partId: string) => {
    if (mode === 'paint' && activePartId === partId) engineRef.current?.cancelPenDraft();
    dispatch({ type: 'removePart', partId });
  };

  const handleSetView = (nextView: ViewName) => {
    engineRef.current?.setView(nextView);
  };

  const handleSelectTarget = (nextId: string) => {
    if (!ready || nextId === targetId) return;
    const engine = engineRef.current;
    if (!engine) return;
    const info: TargetInfo | null = engine.selectTarget(nextId);
    if (!info) return;
    setTargetId(nextId);
    setHasArmor(false);
    setArmorStats(null);
    setArmorError(null);
    setMode('browse');
    dispatch({ type: 'reset', parts: [] });
    setActivePartId(null);
    partNumberRef.current = 1;
    showToast(`制作对象已切换为「${info.name}」`, 'info');
  };

  const handleClearParts = () => {
    dispatch({ type: 'clear' });
    setActivePartId(null);
    partNumberRef.current = 1;
    if (mode === 'paint') setMode('browse');
  };

  const handleExampleOpenings = () => {
    if (!canLoadExample) return;
    if (!engineRef.current) return;
    const part = makeSamplePart();
    partNumberRef.current = 1;
    dispatch({ type: 'replace', parts: [part] });
    setActivePartId(part.id);
    showToast('已载入示例部件：领口、左右袖窿与腰线四条切割线', 'info');
  };

  const handleUndo = () => dispatch({ type: 'undo' });
  const handleRedo = () => dispatch({ type: 'redo' });

  async function loadFiles(files: File[]) {
    const engine = engineRef.current;
    if (!engine || files.length === 0) return;
    const main = files.find((file) =>
      ['glb', 'gltf', 'obj', 'stl', 'fbx'].includes(file.name.split('.').pop()?.toLowerCase() ?? ''),
    );
    const label = main ? main.name : files[0].name;
    setLoading(`正在解析 ${label}…`);
    setReady(false);
    setMode('browse');
    try {
      const info = await engine.loadFiles(files);
      const samplePart = info.isSample ? makeSamplePart() : null;
      setModelInfo(info);
      setTargetId(info.defaultTargetId);
      dispatch({ type: 'reset', parts: samplePart ? [samplePart] : [] });
      setActivePartId(samplePart?.id ?? null);
      partNumberRef.current = 1;
      setHasArmor(false);
      setArmorStats(null);
      setArmorError(null);
      setArmorVisible(true);
      setView('front');
      setReady(true);
      showToast(
        `已载入「${info.name}」· ${info.meshes.length} 个网格，已归一为 1.8 m`,
        'success',
      );
    } catch (error) {
      console.error(error);
      showToast(`载入失败：${friendlyImportError(error, label)}`, 'warn');
      const stillHasModel = engine.hasActiveTarget();
      setReady(stillHasModel);
      if (!stillHasModel) {
        setModelInfo(null);
        setTargetId('');
        dispatch({ type: 'reset', parts: [] });
        setActivePartId(null);
        partNumberRef.current = 1;
        setHasArmor(false);
        setArmorStats(null);
        setArmorError(null);
      }
    } finally {
      setLoading(null);
    }
  }
  loadFilesRef.current = loadFiles;

  const handleFileInput = (event: ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(event.target.files ?? []);
    event.target.value = '';
    if (files.length > 0) void loadFiles(files);
  };

  const handleExport = async () => {
    const engine = engineRef.current;
    if (!engine || !armorStats || exporting) return;
    setExporting(true);
    try {
      const buffer = await engine.exportGLB();
      const blob = new Blob([buffer], { type: 'model/gltf-binary' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      const stamp = new Date();
      const pad = (n: number) => String(n).padStart(2, '0');
      const date = `${stamp.getFullYear()}${pad(stamp.getMonth() + 1)}${pad(stamp.getDate())}-${pad(
        stamp.getHours(),
      )}${pad(stamp.getMinutes())}`;
      link.href = url;
      link.download = `甲构_甲片_${date}.glb`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 4000);
      showToast('甲片已导出为 GLB', 'success');
    } catch (error) {
      console.error(error);
      showToast(`导出失败：${errorMessage(error)}`, 'warn');
    } finally {
      setExporting(false);
    }
  };

  // -------------------------------------------------------------------------
  // Window-level drag & drop, keyboard shortcuts
  // -------------------------------------------------------------------------

  useEffect(() => {
    const hasFiles = (event: DragEvent) =>
      Array.from(event.dataTransfer?.types ?? []).includes('Files');
    let depth = 0;

    const onDragEnter = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      depth += 1;
      setDragging(true);
    };
    const onDragOver = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
    };
    const onDragLeave = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      depth = Math.max(0, depth - 1);
      if (depth === 0) setDragging(false);
    };
    const onDrop = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      depth = 0;
      setDragging(false);
      const files = Array.from(event.dataTransfer?.files ?? []);
      if (files.length > 0) loadFilesRef.current(files);
    };

    window.addEventListener('dragenter', onDragEnter);
    window.addEventListener('dragover', onDragOver);
    window.addEventListener('dragleave', onDragLeave);
    window.addEventListener('drop', onDrop);
    return () => {
      window.removeEventListener('dragenter', onDragEnter);
      window.removeEventListener('dragover', onDragOver);
      window.removeEventListener('dragleave', onDragLeave);
      window.removeEventListener('drop', onDrop);
    };
  }, []);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const editingText =
        target &&
        (target.tagName === 'TEXTAREA' ||
          target.isContentEditable ||
          (target.tagName === 'INPUT' &&
            !['checkbox', 'radio', 'button', 'file', 'range'].includes(
              (target as HTMLInputElement).type,
            )));
      if (editingText) {
        return;
      }
      const mod = event.ctrlKey || event.metaKey;
      const key = event.key.toLowerCase();

      if (mod && key === 'z') {
        event.preventDefault();
        if (event.shiftKey) dispatch({ type: 'redo' });
        else dispatch({ type: 'undo' });
        return;
      }
      if (mod && key === 'y') {
        event.preventDefault();
        dispatch({ type: 'redo' });
        return;
      }
      if (event.key === 'Escape') {
        if (helpOpen) setHelpOpen(false);
        else if (mode === 'paint' && !engineRef.current?.cancelPenDraft()) setMode('browse');
        return;
      }
      if (event.key === 'Enter' && mode === 'paint') {
        event.preventDefault();
        engineRef.current?.finishPenDraft();
        return;
      }
      if ((event.key === 'Backspace' || event.key === 'Delete') && mode === 'paint') {
        if (engineRef.current?.removeLastPenAnchor()) event.preventDefault();
        return;
      }
      if (helpOpen) return;
      if (!ready || mod || event.altKey) return;

      if (key === 'b') {
        handleModeChange(mode === 'paint' ? 'browse' : 'paint');
      } else if (key === 'v') {
        setMode('browse');
      } else if (key === 'g') {
        event.preventDefault();
        handleGenerate();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [ready, helpOpen, mode, handleGenerate]);

  // -------------------------------------------------------------------------
  // Derived view data
  // -------------------------------------------------------------------------

  const schematicParams = params;
  const showArmorButton = ready && armorStats !== null;
  const hasStats = armorStats !== null;
  const statsError = armorError !== null;
  const viewInfo = VIEW_LABELS[view];
  const nextStepLabel = hasArmor ? (hasStats ? '重新生成' : '重新计算') : '生成铠甲';
  const paramsChanged =
    activeForge.thicknessMm !== DEFAULT_FORGE.thicknessMm ||
    activeForge.fit !== DEFAULT_FORGE.fit ||
    activeForge.smoothness !== DEFAULT_FORGE.smoothness ||
    activeForge.bend !== DEFAULT_FORGE.bend ||
    activeForge.straighten !== DEFAULT_FORGE.straighten ||
    activeForge.spherize !== DEFAULT_FORGE.spherize ||
    activeForge.fullSmooth !== DEFAULT_FORGE.fullSmooth ||
    activeForge.boundaryStraight !== DEFAULT_FORGE.boundaryStraight ||
    material !== DEFAULT_PARAMS.material;

  const fitTone = params.fit >= 82 ? '贴身' : params.fit >= 45 ? '适中' : '宽松';

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-block">
          <BrandMark />
          <div>
            <div className="brand-row">
              <span className="brand-zh">甲构</span>
              <span className="brand-en">ARMORFORM</span>
            </div>
            <div className="brand-sub">形甲工坊 · 从轮廓到甲片</div>
          </div>
        </div>

        <div className="topbar-center" aria-hidden="true">
          <span className="crumb">工作台</span>
          <ChevronRight size={13} />
          <span className="project-name">{modelInfo ? `${modelInfo.name} · 甲片草案` : '未命名甲片'}</span>
          <span className="draft-tag">草案</span>
        </div>

        <div className="topbar-actions">
          <span className="privacy-note">
            <span className="privacy-dot" />
            本地运行 · 文件不上传
          </span>
          <span className="topbar-divider" />
          <button
            className="icon-button"
            aria-label="撤销"
            title="撤销上一步切割线操作 (Ctrl+Z)"
            disabled={history.past.length === 0}
            onClick={handleUndo}
          >
            <Undo2 size={16} />
          </button>
          <button
            className="icon-button"
            aria-label="重做"
            title="重做 (Ctrl+Shift+Z)"
            disabled={history.future.length === 0}
            onClick={handleRedo}
          >
            <Redo2 size={16} />
          </button>
          <button className="topbar-link" onClick={() => setHelpOpen(true)}>
            <CircleHelp size={15} />
            指南
          </button>
          <button className="topbar-import" onClick={() => fileInputRef.current?.click()}>
            <Upload size={15} />
            导入模型
          </button>
        </div>
      </header>

      <main className="workspace">
        <aside className="rail rail-left" aria-label="素模与切割线">
          <section className="rail-section">
            <StepHeading
              index="01"
              title="载入素模"
              subtitle="拖入角色，并选中贴合对象"
              complete={ready && !!modelInfo}
            />

            {modelInfo ? (
              <>
                <div className="model-card">
                  <div className="model-icon">
                    <Box size={19} />
                  </div>
                  <div className="model-copy">
                    <div className="model-name-row">
                      <strong title={modelInfo.name}>{modelInfo.name}</strong>
                      <span className="mini-tag">1.80 m</span>
                    </div>
                    <div className="model-meta">
                      {modelInfo.meshes.length} 个网格 ·{' '}
                      {modelInfo.isSample ? '示例素模 · CC0' : modelInfo.sourceName}
                    </div>
                  </div>
                  <button className="model-replace" onClick={() => fileInputRef.current?.click()}>
                    更换
                  </button>
                </div>
                <div className="drop-line">
                  <Upload size={11} />
                  也可把其他模型直接拖进窗口
                </div>

                <div className="field-label-row">
                  <span className="field-label">制作对象</span>
                  <span className="field-note">点选贴合基底</span>
                </div>
                <div className="target-list" role="radiogroup" aria-label="制作对象">
                  {modelInfo.meshes.map((mesh) => {
                    const active = mesh.id === targetId;
                    return (
                      <button
                        key={mesh.id}
                        type="button"
                        role="radio"
                        aria-checked={active}
                        className={`target-row ${active ? 'is-selected' : ''}`}
                        onClick={() => handleSelectTarget(mesh.id)}
                      >
                        <span className="target-radio">
                          {active && <span className="target-radio-dot" />}
                        </span>
                        <span className="target-name" title={mesh.name}>
                          {mesh.name}
                        </span>
                        <span className="target-faces">{formatInt(mesh.triangles)} 面</span>
                      </button>
                    );
                  })}
                </div>
              </>
            ) : (
              <button className="model-empty" onClick={() => fileInputRef.current?.click()}>
                <span className="model-empty-icon">
                  <FileBox size={21} />
                </span>
                <span>
                  <strong>拖入角色模型</strong>
                  <small>或点击选择文件 · GLB / GLTF / OBJ / STL / FBX</small>
                </span>
              </button>
            )}
          </section>

          <div className="rail-rule" />

          <section className="rail-section">
            <StepHeading
              index="02"
              title="创建部件与切线"
              subtitle="先建部件，再在它的子级里用钢笔添加切线"
              complete={hasArmor && hasStats}
            />

            <div className="part-toolbar">
              <button
                type="button"
                className="btn-create-part"
                onClick={handleCreatePart}
                disabled={!ready}
              >
                <Plus size={14} />
                创建部件
              </button>
              <span className="part-toolbar-meta">
                {parts.length > 0 ? `${parts.length} 个部件` : '先创建一个部件'}
              </span>
            </div>
            <p className="tool-note">
              一个部件可以有多条子级切线；切线颜色由系统自动分配，只用来区分线条。
            </p>

            <div className="mode-switch" role="group" aria-label="操作模式">
              <button
                type="button"
                className={`mode-button ${mode === 'browse' ? 'is-active' : ''}`}
                aria-pressed={mode === 'browse'}
                onClick={() => handleModeChange('browse')}
              >
                <MousePointer2 size={14} />
                浏览
                <span className="kbd kbd-soft">V</span>
              </button>
              <button
                type="button"
                className={`mode-button ${mode === 'paint' ? 'is-active' : ''}`}
                aria-pressed={mode === 'paint'}
                disabled={!ready}
                onClick={() => handleModeChange('paint')}
                title={activePart ? `用钢笔给「${activePart.name}」添加切线` : '先创建或选中一个部件'}
              >
                <PenLine size={14} />
                钢笔切线
                <span className="kbd kbd-soft">B</span>
              </button>
            </div>

            {mode === 'paint' ? (
              <div className="paint-tip">
                <span className="paint-tip-dot" />
                <p>
                  钢笔：单击落点，按住拖动拉出对称手柄；再点下一点。点起点闭合，Enter / 双击完成开放曲线。Backspace 删一点，Esc 取消当前线或退出。
                  <strong className="paint-tip-part">当前：{activePart?.name ?? '未选部件'}</strong>
                </p>
              </div>
            ) : (
              <p className="tool-note">
                点部件卡下方的「添加切线」进入钢笔工具；视角会锁定为正交正视图。
              </p>
            )}

            <div className="cut-options" aria-label="切割线选项">
              <label className="cut-toggle" title="每一笔同时生成一条沿 X=0 镜像的切割线">
                <input
                  type="checkbox"
                  checked={symmetryX}
                  onChange={(event) => setSymmetryX(event.target.checked)}
                />
                左右对称（X）
              </label>
              <label className="cut-toggle" title="切割线两端自动延伸到素模外轮廓，短线也会贯穿">
                <input
                  type="checkbox"
                  checked={autoExtend}
                  onChange={(event) => setAutoExtend(event.target.checked)}
                />
                两端自动延伸至外轮廓
              </label>
            </div>

            {parts.length > 0 ? (
              <div className="part-list" aria-label="部件与子级切线">
                {parts.map((part) => {
                  const isActive = part.id === activePartId;
                  const enabledCount = part.openings.filter((opening) => opening.enabled).length;
                  const inPenMode = isActive && mode === 'paint';
                  return (
                    <div className={`part-card ${isActive ? 'is-active' : ''}`} key={part.id}>
                      <div className="part-head">
                        <button
                          type="button"
                          className="part-select"
                          aria-pressed={isActive}
                          title="设为当前部件"
                          onClick={() => handleSelectPart(part.id)}
                        >
                          <span className="part-caret">
                            {isActive ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                          </span>
                          <span className="part-head-copy">
                            <strong>{part.name}</strong>
                            <small>
                              {part.openings.length} 条切线
                              {enabledCount !== part.openings.length
                                ? ` · ${enabledCount} 启用`
                                : ''}
                              {part.cover ? ' · 覆盖' : ''}
                            </small>
                          </span>
                        </button>
                        <button
                          type="button"
                          className="opening-icon-button danger"
                          aria-label={`删除${part.name}`}
                          title={`删除${part.name}`}
                          onClick={() => handleDeletePart(part.id)}
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>

                      <div className="part-children">
                        {part.openings.length > 0 ? (
                          part.openings.map((opening, index) => (
                            <div
                              key={opening.id}
                              className={`opening-row part-cut-row ${opening.enabled ? '' : 'is-disabled'}`}
                            >
                              <span className="cut-branch" aria-hidden="true" />
                              <span
                                className="opening-swatch"
                                style={{
                                  backgroundColor: opening.color,
                                  boxShadow: `0 0 10px ${opening.color}55`,
                                }}
                              />
                              <span className="opening-name">
                                {opening.label ?? `切线 ${String(index + 1).padStart(2, '0')}`}
                              </span>
                              <button
                                type="button"
                                className={`opening-icon-button flip-button ${opening.flip ? 'is-active' : ''}`}
                                aria-label={opening.flip ? '取消翻转此切线' : '翻转此切线'}
                                aria-pressed={!!opening.flip}
                                title={opening.flip ? '已翻转：保留另一侧；点击恢复' : '翻转：保留这条切线的另一侧'}
                                onClick={() =>
                                  dispatch({
                                    type: 'flipOpening',
                                    partId: part.id,
                                    openingId: opening.id,
                                  })
                                }
                              >
                                <FlipVertical2 size={13} />
                              </button>
                              <button
                                type="button"
                                className="opening-icon-button"
                                aria-label={opening.enabled ? '停用此切线' : '启用此切线'}
                                aria-pressed={!opening.enabled}
                                title={opening.enabled ? '停用此切线（仍保留曲线）' : '重新启用此切线'}
                                onClick={() =>
                                  dispatch({
                                    type: 'toggleOpening',
                                    partId: part.id,
                                    openingId: opening.id,
                                  })
                                }
                              >
                                {opening.enabled ? <Eye size={14} /> : <EyeOff size={14} />}
                              </button>
                              <button
                                type="button"
                                className="opening-icon-button danger"
                                aria-label="删除此切线"
                                title="删除此切线"
                                onClick={() =>
                                  dispatch({
                                    type: 'removeOpening',
                                    partId: part.id,
                                    openingId: opening.id,
                                  })
                                }
                              >
                                <Trash2 size={14} />
                              </button>
                            </div>
                          ))
                        ) : (
                          <div className="part-empty">还没有切线，点下方按钮开始。</div>
                        )}
                      </div>

                      <button
                        type="button"
                        className={`part-add-cut ${inPenMode ? 'is-on' : ''}`}
                        onClick={() => handleAddCut(part.id)}
                        aria-label={`给${part.name}添加切线`}
                      >
                        <Plus size={13} />
                        {inPenMode ? '在钢笔工具里继续添加' : '添加切线'}
                      </button>
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="opening-empty">
                <span className="opening-empty-icon">
                  <PenLine size={17} />
                </span>
                <div>
                  <strong>还没有部件</strong>
                  <p>点上方「创建部件」，然后在它的子级里用钢笔工具添加切线。</p>
                </div>
              </div>
            )}

            {allOpeningsDisabled && (
              <div className="inline-note">
                <Info size={13} />
                所有切割线都已停用。至少启用一条，才能围出甲面。
              </div>
            )}

            <div className="opening-actions">
              {canLoadExample ? (
                <button
                  type="button"
                  className="text-button"
                  onClick={handleExampleOpenings}
                  disabled={!ready}
                >
                  <Sparkles size={13} />
                  载入示例部件
                </button>
              ) : (
                <span />
              )}
              {parts.length > 0 && (
                <button type="button" className="text-button" onClick={handleClearParts}>
                  <Eraser size={13} />
                  清空全部
                </button>
              )}
            </div>

            {activePart && (
              <div className="seed-note">
                <Crosshair size={12} />
                {activeSeed ? (
                  <>
                    <span>已为「{activePart.name}」指定填充起点</span>
                    <button
                      type="button"
                      className="text-inline"
                      onClick={() =>
                        dispatch({
                          type: 'setPartSeed',
                          partId: activePart.id,
                          seed: null,
                        })
                      }
                    >
                      恢复自动
                    </button>
                  </>
                ) : (
                  <span>
                    <span className="kbd kbd-soft">Shift</span> + 单击甲面区域，为「{activePart.name}」指定填充起点
                  </span>
                )}
              </div>
            )}
          </section>
        </aside>

        <section className={`stage ${mode === 'paint' ? 'is-painting' : ''}`} aria-label="三维工作区">
          <div className="stage-backdrop" aria-hidden="true" />
          <div className="viewport-host" ref={viewportRef} />

          <div className="view-tabs" role="group" aria-label="观察视角">
            {VIEW_BUTTONS.map((item) => {
              const active = view === item.id;
              const blocked = mode === 'paint' && item.id !== 'front';
              return (
                <button
                  key={item.id}
                  type="button"
                  className={active ? 'is-active' : ''}
                  aria-pressed={active}
                  disabled={blocked || !ready}
                  title={blocked ? '钢笔模式下视角锁定为正视图' : `切换到${item.label}视角`}
                  onClick={() => handleSetView(item.id)}
                >
                  {item.label}
                </button>
              );
            })}
          </div>

          <div className="stage-readout" aria-hidden="true">
            <span className="readout-line" />
            <span>{viewInfo.en}</span>
            <span className="readout-dot">/</span>
            <span>{viewInfo.zh}</span>
            <span className="readout-dot">·</span>
            <span>ORTHO</span>
          </div>

          <div className="stage-top-right">
            <button
              type="button"
              className={`stage-pill ${armorVisible && mode !== 'paint' ? 'is-on' : ''}`}
              aria-label={armorVisible ? '隐藏甲片，查看素模' : '显示甲片'}
              aria-pressed={armorVisible && mode !== 'paint'}
              disabled={!showArmorButton || mode === 'paint'}
              title={
                mode === 'paint'
                  ? '画线时自动隐藏甲片'
                  : !showArmorButton
                    ? '生成铠甲后可以在这里对比素模'
                    : armorVisible
                      ? '隐藏甲片，对比素模'
                      : '显示甲片'
              }
              onClick={() => setArmorVisible((visible) => !visible)}
            >
              {armorVisible && mode !== 'paint' ? <Eye size={15} /> : <EyeOff size={15} />}
              <span>甲片</span>
            </button>
          </div>

          {mode === 'paint' && ready && (
            <div className="paint-guide">
              <Lock size={12} />
              <span>正投影 · 钢笔工具</span>
              <span className="guide-sep">·</span>
              <span>点起点闭合 / Enter 完成</span>
            </div>
          )}

          <div className="stage-bottom-left">
            <div className={`mode-pill ${mode === 'paint' ? 'is-paint' : ''}`}>
              <span className="mode-pill-dot" />
              {mode === 'paint' ? <PenLine size={13} /> : <MousePointer2 size={13} />}
              <span>{mode === 'paint' ? '钢笔' : '浏览'}</span>
              <span className="mode-pill-dim">{mode === 'paint' ? '· 正投影' : '· 可旋转'}</span>
            </div>
          </div>

          <div className="stage-bottom-right" aria-hidden="true">
            {mode === 'paint' ? (
              <>
                <span>单击 落点</span>
                <span>按住拖动 拉手柄</span>
                <span>Enter 完成</span>
                <span>Esc 取消 / 退出</span>
                <span>Shift+单击 设起点</span>
                <span>右键 退出</span>
              </>
            ) : (
              <>
                <span>拖动 旋转</span>
                <span>滚轮 缩放</span>
                <span>右键 平移</span>
              </>
            )}
          </div>

          {!ready && !loading && (
            <div className="empty-stage">
              <span className="empty-stage-icon">
                {fatalError ? <AlertTriangle size={26} /> : <FileBox size={28} />}
              </span>
              <h2>{fatalError ? '无法启动三维工作区' : '把角色素模放进来'}</h2>
              <p>
                {fatalError
                  ? fatalError
                  : '拖入 GLB、GLTF、OBJ、STL 或 FBX，选为制作对象后就能开始画切割线。'}
              </p>
              {!fatalError && (
                <button className="btn btn-primary" onClick={() => fileInputRef.current?.click()}>
                  <Upload size={16} />
                  选择模型文件
                </button>
              )}
            </div>
          )}

          {loading && (
            <div className="loading-veil" role="status" aria-live="polite">
              <span className="loading-mark">
                <LoaderCircle size={22} className="spin" />
              </span>
              <span className="loading-text">{loading}</span>
              <span className="loading-sub">正在归一尺寸与准备贴合表面</span>
            </div>
          )}
        </section>

        <aside className="rail rail-right" aria-label="锻造参数与导出">
          <section className="rail-section">
            <StepHeading
              index="03"
              title="锻造参数"
              subtitle="厚度、贴合与平滑按部件独立调整"
            />

            {activePart ? (
              <label className="cover-part-field forge-part-field">
                <span>参数所属部件</span>
                <select
                  aria-label="锻造参数所属部件"
                  value={activePart.id}
                  onChange={(event) => handleSelectPart(event.target.value)}
                >
                  {parts.map((part) => (
                    <option key={part.id} value={part.id}>
                      {part.name} · {part.thicknessMm.toFixed(1)} mm / {part.fit}% / {part.smoothness}%
                    </option>
                  ))}
                </select>
              </label>
            ) : (
              <p className="cover-empty">先在左侧创建或选中一个部件。</p>
            )}

            <SectionSchematic params={schematicParams} />

            <div className="params">
              <ParamSlider
                label="厚度"
                hint="甲片内外壁的间距"
                value={params.thicknessMm}
                min={1}
                max={20}
                step={0.5}
                unit="mm"
                decimals={1}
                leftEnd="轻薄"
                rightEnd="厚重"
                onChange={(value) => handleForgeChange({ thicknessMm: value })}
              />
              <ParamSlider
                label="贴合度"
                hint="甲片与素模之间的浮起间隙"
                value={params.fit}
                min={0}
                max={100}
                step={1}
                unit="%"
                leftEnd="宽松"
                rightEnd="贴身"
                onChange={(value) => handleForgeChange({ fit: value })}
              />
              <ParamSlider
                label="表面平滑度"
                hint="桥接凹槽，柔化素模的肌肉起伏"
                value={params.smoothness}
                min={0}
                max={100}
                step={1}
                unit="%"
                leftEnd="保留起伏"
                rightEnd="柔化细节"
                onChange={(value) => handleForgeChange({ smoothness: value })}
              />
              <div className="shape-head">
                <span className="field-label">造型 · 当前部件</span>
                <span className="field-note">额外的形变，0 为原形</span>
              </div>
              <ParamSlider
                label="弯曲度"
                hint="沿宽度轴把整片甲面弓弯；负值向后、正值向前"
                value={params.bend}
                min={-100}
                max={100}
                step={1}
                unit=""
                leftEnd="向后弯"
                rightEnd="向前弯"
                onChange={(value) => handleForgeChange({ bend: value })}
              />
              <ParamSlider
                label="平直度"
                hint="在平滑度之外继续压平局部凸起和凹槽"
                value={params.straighten}
                min={0}
                max={100}
                step={1}
                unit="%"
                leftEnd="保留起伏"
                rightEnd="压平起伏"
                onChange={(value) => handleForgeChange({ straighten: value })}
              />
              <ParamSlider
                label="球形化"
                hint="从部件中心向外鼓起，把轮廓拉向球形"
                value={params.spherize}
                min={0}
                max={100}
                step={1}
                unit="%"
                leftEnd="原形"
                rightEnd="球形"
                onChange={(value) => handleForgeChange({ spherize: value })}
              />
              <ParamSlider
                label="完全平滑"
                hint="连高凸的棱也一起抹平；比表面平滑度更彻底，100% 得到最圆滑的壳"
                value={params.fullSmooth}
                min={0}
                max={100}
                step={1}
                unit="%"
                leftEnd="保留棱线"
                rightEnd="完全平滑"
                onChange={(value) => handleForgeChange({ fullSmooth: value })}
              />
              <ParamSlider
                label="边界平直"
                hint="取上下开口边界最外侧的端点，把左右和前后侧影都拉成直边；中间平滑跟随"
                value={params.boundaryStraight}
                min={0}
                max={100}
                step={1}
                unit="%"
                leftEnd="跟随身体"
                rightEnd="拉直边界"
                onChange={(value) => handleForgeChange({ boundaryStraight: value })}
              />
            </div>

            <div className="material-head">
              <span className="field-label">甲面材质</span>
              <span className="material-current">{materialPreset.caption}</span>
            </div>
            <div className="material-grid" role="radiogroup" aria-label="甲面材质">
              {ARMOR_MATERIAL_ORDER.map((key) => {
                const preset = ARMOR_MATERIALS[key];
                const active = material === key;
                return (
                  <button
                    key={key}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    className={`material-card ${active ? 'is-selected' : ''}`}
                    onClick={() => setMaterial(key as ArmorMaterialKey)}
                  >
                    <span
                      className="material-swatch"
                      style={
                        {
                          '--sw': preset.swatch,
                        } as CSSProperties
                      }
                    />
                    <span className="material-copy">
                      <strong>{preset.label}</strong>
                      <small>{key === 'bronze' ? '暖金' : key === 'steel' ? '冷银' : '墨色'}</small>
                    </span>
                  </button>
                );
              })}
            </div>

            <div className="param-foot">
              <span className="fit-readout">
                <span className="fit-badge">{fitTone}</span>
                <span>当前内壁间隙约 {(2.5 + (1 - params.fit / 100) * 26.5).toFixed(1)} mm</span>
              </span>
              <button
                type="button"
                className="text-button small"
                disabled={!paramsChanged}
                onClick={handleResetForge}
              >
                <RotateCcw size={12} />
                恢复默认
              </button>
            </div>
          </section>

          <div className="rail-rule" />

          <section className="rail-section cover-panel" aria-label="部件覆盖设置">
            <StepHeading
              index="03B"
              title="部件覆盖"
              subtitle="沿表面法线抬起重叠区域，并调平滑过渡"
            />
            {!activePart ? (
              <p className="cover-empty">先在左侧创建或选中一个部件。</p>
            ) : (
              <>
                <label className="cover-part-field">
                  <span>参数所属部件</span>
                  <select
                    aria-label="覆盖参数所属部件"
                    value={activePart.id}
                    onChange={(event) => handleSelectPart(event.target.value)}
                  >
                    {parts.map((part) => (
                      <option key={part.id} value={part.id}>
                        {part.name}
                        {part.cover ? ' · 覆盖' : ''}
                      </option>
                    ))}
                  </select>
                </label>
                <div className={`cover-panel-body ${activePart.cover ? 'is-on' : ''}`}>
                  <label
                    className="cover-toggle"
                    title="在它与其它部件的投影重叠处将这块甲片沿表面法线抬起，并平滑地降回原来的高度"
                  >
                    <input
                      type="checkbox"
                      checked={activePart.cover}
                      onChange={(event) =>
                        dispatch({
                          type: 'updatePartCover',
                          partId: activePart.id,
                          patch: { cover: event.target.checked },
                        })
                      }
                    />
                    <span className="cover-title">覆盖其它部件</span>
                    <span className="cover-hint">沿法线抬升</span>
                  </label>
                  {activePart.cover && (
                    <div className="cover-controls">
                      <label className="cover-slider">
                        <span>抬升</span>
                        <input
                          type="range"
                          aria-label={`${activePart.name}覆盖抬升`}
                          min={1}
                          max={30}
                          step={0.5}
                          value={activePart.coverLiftMm}
                          onChange={(event) =>
                            dispatch({
                              type: 'updatePartCover',
                              partId: activePart.id,
                              patch: { coverLiftMm: Number(event.target.value) },
                            })
                          }
                        />
                        <output>{activePart.coverLiftMm.toFixed(1)} mm</output>
                      </label>
                      <label className="cover-slider">
                        <span>过渡</span>
                        <input
                          type="range"
                          aria-label={`${activePart.name}覆盖过渡宽度`}
                          min={2}
                          max={60}
                          step={1}
                          value={activePart.coverTransitionMm}
                          onChange={(event) =>
                            dispatch({
                              type: 'updatePartCover',
                              partId: activePart.id,
                              patch: { coverTransitionMm: Number(event.target.value) },
                            })
                          }
                        />
                        <output>{activePart.coverTransitionMm.toFixed(0)} mm</output>
                      </label>
                      <p className="cover-note">
                        沿表面法线抬起（肩部向上、侧腰向外）；实际抬升至少为壁厚 + 1 mm，过渡在重叠边界外侧平滑降回。
                      </p>
                    </div>
                  )}
                </div>
              </>
            )}
          </section>

          <div className="rail-rule" />

          <section className="rail-section rail-export">
            <StepHeading
              index="04"
              title="生成与导出"
              subtitle="确认造型，再带走这片甲"
            />

            {armorError && (
              <div className="result-card result-card-error" role="alert">
                <span className="result-error-icon">
                  <AlertTriangle size={16} />
                </span>
                <div>
                  <strong>还没有围出可用的甲面</strong>
                  <p>{armorError.message}</p>
                </div>
              </div>
            )}

            {armorStats && !armorError && (
              <div className="result-card result-card-ready" aria-live="polite">
                <div className="result-top">
                  <span className="result-status">
                    <span className="status-dot" />
                    {armorStats.parts.length > 1
                      ? `${armorStats.parts.length} 个部件已生成`
                      : '甲片已生成'}
                  </span>
                  <span className="result-time">{(armorStats.generationMs / 1000).toFixed(2)} s</span>
                </div>
                <div className="result-title">
                  {armorStats.parts.length > 1 ? '铠甲组' : '甲片'} · {materialPreset.label}
                  <span className="result-title-en">
                    {armorStats.parts.length > 1 ? 'ARMOR SET' : 'PLATE'}
                  </span>
                </div>
                <div className="result-stats">
                  <div>
                    <span>三角面</span>
                    <strong>{formatInt(armorStats.triangles)}</strong>
                  </div>
                  <div>
                    <span>壳体</span>
                    <strong className="ok">
                      <ShieldCheck size={12} />
                      闭合双壁
                    </strong>
                  </div>
                  <div>
                    <span>内壁间隙</span>
                    <strong>
                      {(activeArmorPart?.clearanceMm ?? armorStats.clearanceMm).toFixed(1)} mm
                    </strong>
                  </div>
                  <div>
                    <span>壁厚</span>
                    <strong>
                      {(activeArmorPart?.thicknessMm ?? armorStats.thicknessMm).toFixed(1)} mm
                    </strong>
                  </div>
                </div>
                <div className="result-parts" aria-label="已生成的部件">
                  {armorStats.parts.map((part) => (
                    <span className="result-part" key={part.id}>
                      <span
                        className="result-part-swatch"
                        style={{ backgroundColor: part.colors[0] ?? '#8c9288' }}
                      />
                      {part.name}
                      {part.cover && <span className="result-part-cover">覆盖</span>}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {!armorStats && !armorError && (
              <div className="result-placeholder">
                <span className="result-placeholder-icon">
                  <Hammer size={17} />
                </span>
                <div>
                  <strong>准备就绪</strong>
                  <p>
                    {hasOpenings
                      ? '点击「生成铠甲」，每个部件会按自己的切线生成一片闭合甲片。'
                      : '先创建部件并添加切线，再生成铠甲。也可以先载入示例部件。'}
                  </p>
                </div>
              </div>
            )}

            <div className="action-stack">
              <button
                type="button"
                className={`btn btn-generate ${hasStats ? 'btn-secondary' : 'btn-primary'}`}
                disabled={!ready}
                onClick={handleGenerate}
              >
                <Hammer size={17} />
                <span>{nextStepLabel}</span>
                <span className="btn-kbd">G</span>
              </button>
              <button
                type="button"
                className={`btn btn-export ${hasStats ? 'btn-primary' : 'btn-secondary'}`}
                disabled={!hasStats || exporting}
                onClick={handleExport}
              >
                {exporting ? <LoaderCircle size={17} className="spin" /> : <Download size={17} />}
                <span>{exporting ? '正在导出…' : '导出 GLB'}</span>
                {!exporting && <span className={`btn-kbd ${hasStats ? 'btn-kbd-dark' : ''}`}>.glb</span>}
              </button>
            </div>

            <div className="export-note">
              <Info size={12} />
              <span>
                {hasStats
                  ? '仅导出甲片 · 米制 · Y 轴向上 · 含外壁与内衬两种材质'
                  : '生成后自动开启参数实时预览；导出文件只包含甲片。'}
              </span>
            </div>
          </section>
        </aside>
      </main>

      <input
        ref={fileInputRef}
        className="visually-hidden"
        type="file"
        multiple
        accept={FILE_ACCEPT}
        aria-label="导入角色模型文件"
        onChange={handleFileInput}
      />

      <HelpDialog open={helpOpen} onClose={() => setHelpOpen(false)} />

      {dragging && (
        <div className="drop-overlay" role="presentation">
          <div className="drop-overlay-inner">
            <span className="drop-icon">
              <Upload size={30} />
            </span>
            <strong>松开，载入素模</strong>
            <span>GLB · GLTF · OBJ · STL · FBX　可同时拖入贴图与 .bin 文件</span>
          </div>
        </div>
      )}

      {toast && (
        <div className={`toast toast-${toast.tone}`} role="status" aria-live="polite">
          <span className="toast-icon">
            {toast.tone === 'success' ? (
              <CheckCircle2 size={15} />
            ) : toast.tone === 'warn' ? (
              <AlertTriangle size={15} />
            ) : (
              <Info size={15} />
            )}
          </span>
          <span className="toast-message">{toast.message}</span>
          <button
            type="button"
            className="toast-close"
            aria-label="关闭提示"
            onClick={() => setToast(null)}
          >
            <X size={13} />
          </button>
        </div>
      )}
    </div>
  );
}

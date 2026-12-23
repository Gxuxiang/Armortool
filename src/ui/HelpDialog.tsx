import { useEffect, useRef } from 'react';
import { X } from 'lucide-react';

interface Props {
  open: boolean;
  onClose: () => void;
}

const SHORTCUTS: [string, string][] = [
  ['B', '进入 / 退出钢笔切线'],
  ['V', '回到浏览模式'],
  ['Enter', '完成当前开放曲线'],
  ['Backspace', '删去当前最后一个锚点'],
  ['G', '生成或重新计算铠甲'],
  ['Ctrl + Z', '撤销上一步部件 / 切线操作'],
  ['Ctrl + Shift + Z', '重做'],
  ['Esc', '取消未完成的曲线；再按退出；或关闭本页'],
];

export function HelpDialog({ open, onClose }: Props) {
  const closeRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (open) closeRef.current?.focus();
  }, [open]);
  if (!open) return null;

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <section
        className="help-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="help-title"
      >
        <button
          ref={closeRef}
          className="icon-button help-close"
          aria-label="关闭指南"
          onClick={onClose}
        >
          <X size={17} />
        </button>
        <div className="help-kicker">FIELD GUIDE / 01</div>
        <h2 id="help-title">打甲指南</h2>
        <p className="help-lead">
          先创建部件，再用钢笔给这个部件添加子级切线。颜色只区分线条，不再代表部件。
        </p>

        <div className="help-steps">
          <article>
            <span className="help-step-number">01</span>
            <h3>载入并选中素模</h3>
            <p>
              拖入角色文件，在「制作对象」里选中贴合基底。模型会自动归一为 1.8 m 并站在地面原点；也可直接用示例素模试手。
            </p>
          </article>
          <article>
            <span className="help-step-number">02</span>
            <h3>创建部件，用钢笔添加切线</h3>
            <p>
              点「创建部件」生成一个独立部件，再点部件下方的「添加切线」进入钢笔工具。镜头会锁定为正交正视图：单击落点，按住拖动拉出对称手柄；点回第一个锚点可闭合，<span className="kbd">Enter</span> 或双击完成开放曲线；<span className="kbd">Backspace</span> 删去最后一个点。切线颜色自动分配。<br />可开启「左右对称（X）」同时生成镜像切线；「两端自动延伸」会把短线两端补到外轮廓。每条切线旁的翻转按钮可以对调「保留哪一侧」，不移动曲线。
            </p>
          </article>
          <article>
            <span className="help-step-number">03</span>
            <h3>生成，再调整到满意</h3>
            <p>
              每个部件从自己的填充起点扩散出边界内的甲面，再沿法线偏移并加厚成闭合壳体；多个部件组合成一套铠甲。修改任意参数会立刻重塑全部部件；按住{' '}
              <span className="kbd">Shift</span> 在甲面区域内单击，可把当前部件的起点换到别的封闭区域（不需要点到模型表面）。<br />
              在右侧「03B · 部件覆盖」面板里选择部件并打开「覆盖其它部件」后，它在与其它部件重叠的地方会沿表面法线整层抬起；用「抬升」和「过渡」两个滑杆调整高度及平滑过渡的宽度。
            </p>
          </article>
        </div>

        <div className="help-two-col">
          <div>
            <h4>三个参数在改变什么（每个部件独立）</h4>
            <p className="help-param-note">
              滑杆只作用于右侧「参数所属部件」选中的部件；切换部件后各自的数值会保留。甲面材质仍是全局选择。
            </p>
            <p className="help-param-note">
              「造型」里还有弯曲度、平直度、球形化、完全平滑、边界平直五个形变滑杆，也都保存在当前部件上：弯曲度让整片向前/向后弓弯，平直度压平局部起伏，球形化把低处沿径向推圆；如果表面或轮廓还是跟着肌肉有高有低，把「完全平滑」拉到 100% 可把高凸也一起抹平，开口的边界环也会一起光顺；如果两侧轮廓仍是波浪形，再用「边界平直」按上下开口边界最外侧的端点把左右和前后侧影都连成直边（多开口时真正的开口边界环保持固定，单条闭合边界的前片也允许轮廓顶点移动）。边界平直和完全平滑同时使用时，边界平直优先接管轮廓，完全平滑只平滑面内。
            </p>
            <dl className="help-params">
              <div>
                <dt>厚度</dt>
                <dd>外壁到内壁的距离。越大越像厚重的板甲，边缘壁也越明显。</dd>
              </div>
              <div>
                <dt>贴合度</dt>
                <dd>越高，内壁离素模越近；越低，甲片整体向外浮起、轮廓更宽松。</dd>
              </div>
              <div>
                <dt>表面平滑度</dt>
                <dd>越高，越会桥接素模的凹槽并柔化起伏；它只向外填平，不会把甲压进身体。</dd>
              </div>
            </dl>
          </div>
          <div>
            <h4>快捷键</h4>
            <ul className="help-shortcuts">
              {SHORTCUTS.map(([key, text]) => (
                <li key={key}>
                  <span className="kbd">{key}</span>
                  <span>{text}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>

        <div className="help-notes">
          <strong>边界说明</strong>
          <p>
            当前版本按正视图的 X/Y 投影求解，适合中性站姿 / A 字的角色。甲片以开口与外轮廓围成的连通区域为准；重叠的头发、披风等与目标区域投影重合时也会被选中。所有计算都在本机浏览器完成，模型不会上传。
          </p>
          <p className="help-credit">
            示例素模基于 MakeHuman / anny 的 CC0 基础网格；甲片导出为 Y 轴向上的二进制 GLB。
          </p>
        </div>

        <button className="btn btn-primary help-start" onClick={onClose}>
          开始制作
        </button>
      </section>
    </div>
  );
}

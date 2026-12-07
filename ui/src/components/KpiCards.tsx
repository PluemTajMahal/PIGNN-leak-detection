import { animate, useMotionValue, useTransform, motion } from "framer-motion";
import { useEffect } from "react";

function AnimatedNumber({ value, decimals = 0 }: { value: number; decimals?: number }) {
  const mv = useMotionValue(0);
  const out = useTransform(mv, (v) => v.toFixed(decimals));
  useEffect(() => {
    const controls = animate(mv, value, { duration: 1.1, ease: "easeOut" });
    return controls.stop;
  }, [value, mv]);
  return <motion.span>{out}</motion.span>;
}

interface Kpi {
  label: string;
  value: number;
  decimals?: number;
  suffix?: string;
}

export default function KpiCards({ kpis }: { kpis: Kpi[] }) {
  return (
    <div className="kpis">
      {kpis.map((k, i) => (
        <motion.div
          key={k.label}
          className="panel kpi"
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: i * 0.08 }}
        >
          <div className="label">{k.label}</div>
          <div className="value mono">
            <AnimatedNumber value={k.value} decimals={k.decimals ?? 0} />
            {k.suffix && <small> {k.suffix}</small>}
          </div>
          <div className="glowline" />
        </motion.div>
      ))}
    </div>
  );
}

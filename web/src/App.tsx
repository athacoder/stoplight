import { useEffect, useMemo, useRef, useState } from "react";

type Limit = number | null; // null: no limit yet, too few blocks
type Band = [estimate: number[], low: Limit[], high: Limit[]];
interface City {
  drivers: number;
  pressure: number;
  truth: number;
  base: number;
  designs: Record<"usual test" | "riders" | "switchback", { estimate: number; covers: number; example: Band }>;
  supply: { change: number; seen: number };
}
interface Study {
  days: number;
  runs: number;
  quiet: { runs: number; by_day: Record<Look, number[]>; first_hundred: Record<Look, number[]> };
  cities: City[];
  blocks: { hours: number; skip: number; estimate: number; width: number }[];
  speed: { lift: number; design: string; found: number; days: number | null }[];
  email: {
    customers: number;
    arms: { none: number };
    visit: Record<string, number>;
    spend: Record<string, number>;
    noise_removed: number;
    effect: { none: number; men: number; gap: number[] };
  } | null;
}
type Look = "textbook" | "effect";
const pct = (v: number, d = 0) => `${(v * 100).toFixed(d)}%`;

export function App() {
  const [study, setStudy] = useState<Study | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}study.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then(setStudy, () => setFailed(true));
  }, []);
  if (failed) return <p className="pad" role="alert">No results yet. Run: stoplight study</p>;
  if (!study) return <p className="pad">Loading…</p>;
  return (
    <>
      <Lights study={study} />
      <main>
        <Shortage study={study} />
        <Price study={study} />
        {study.email && <Email email={study.email} />}
        <section>
          <h2>Check your own test</h2>
          <p>One row for each unit, or for each visit in a switchback. The answer is green, amber or red, and so is the exit code.</p>
          <pre tabIndex={0}>stoplight check test.csv --planned 20000{"\n"}stoplight check rides.parquet --planned 56 --block-hours 6 --skip-hours 1.5</pre>
        </section>
      </main>
    </>
  );
}

/** One hundred tests of a change that does nothing. Every lit lamp is a mistake. */
function Lights({ study }: { study: Study }) {
  const [day, setDay] = useState(study.days);
  const [look, setLook] = useState<Look>("textbook");
  const [playing, setPlaying] = useState(false);
  const timer = useRef(0);
  useEffect(() => {
    if (!playing) return;
    timer.current = window.setInterval(() => setDay((d) => {
      if (d >= study.days) { setPlaying(false); return d; }
      return d + 1;
    }), 180);
    return () => clearInterval(timer.current);
  }, [playing, study.days]);
  const firsts = study.quiet.first_hundred[look];
  const lit = firsts.filter((f) => f > 0 && f <= day).length;
  const play = () => {
    if (day >= study.days) setDay(1);
    setPlaying(!playing);
  };
  return (
    <header>
      <div>
        <p className="brand">Stoplight</p>
        <h1>{lit} of 100 useless changes got a green light</h1>
        <p className="lead">
          A hundred A/B tests of a change that does nothing, looked at once a day. A lamp lights when the test first calls an effect.
          {" "}Over {study.quiet.runs.toLocaleString("en-IN")} such tests, {pct(study.quiet.by_day[look][day - 1]!, 1)} were fooled by day {day}.
        </p>
        <fieldset>
          <legend>Interval</legend>
          <button type="button" aria-pressed={look === "textbook"} onClick={() => setLook("textbook")}>Textbook</button>
          <button type="button" aria-pressed={look === "effect"} onClick={() => setLook("effect")}>Safe to look at daily</button>
        </fieldset>
        <div className="day">
          <button type="button" onClick={play}>{playing ? "Pause" : "Play"}</button>
          <label htmlFor="day">Day {day}</label>
          <input id="day" type="range" min={1} max={study.days} value={day} onChange={(e) => { setPlaying(false); setDay(Number(e.target.value)); }} />
        </div>
      </div>
      <div className="lamps" role="img" aria-label={`${lit} of 100 lamps are lit on day ${day}`}>
        {firsts.map((f, i) => <i key={i} className={f > 0 && f <= day ? "on" : ""} />)}
      </div>
    </header>
  );
}

function Shortage({ study }: { study: Study }) {
  const [at, setAt] = useState(3);
  const c = study.cities[at]!;
  const top = 0.06;
  const bars = [
    ["True effect", c.truth, "true"],
    ["Usual test, riders split in two", c.designs["usual test"].estimate, "usual"],
    ["Switchback, whole city on or off", c.designs.switchback.estimate, "back"],
  ] as const;
  return (
    <section>
      <h2>When riders compete for drivers, the usual test counts the same ride twice</h2>
      <p>
        Give half the riders a better app and they book more. They also take drivers the other half needed, so the other half books less.
        The gap between the halves grows on both sides. Turning the change on and off for the whole city avoids this.
      </p>
      <fieldset className="drivers">
        <legend>Drivers in the city, for 100 riders an hour</legend>
        {study.cities.map((x, i) => (
          <button key={x.drivers} type="button" aria-pressed={i === at} onClick={() => setAt(i)}>{x.drivers}</button>
        ))}
      </fieldset>
      <div className="bars">
        {bars.map(([name, v, kind]) => (
          <div key={kind}>
            <span>{name}</span>
            <div className="track"><i className={kind} style={{ width: `${(v / top) * 100}%` }} /></div>
            <b>+{(v * 100).toFixed(1)}</b>
          </div>
        ))}
      </div>
      <p>
        Extra bookings per 100 riders, average of {study.runs} simulated tests of {study.days} days. The usual test reports{" "}
        <b>{(c.designs["usual test"].estimate / c.truth).toFixed(1)} times</b> the true effect. The switchback also showed fewer free
        drivers while the change was on in {pct(c.supply.seen, 1)} of tests, which is the warning that riders affect each other.
      </p>
      <div className="pair">
        <Chart title="Usual test" note={`Interval held the truth on all ${study.days} days in ${pct(c.designs["usual test"].covers)} of tests`} band={c.designs["usual test"].example} truth={c.truth} kind="usual" />
        <Chart title="Switchback" note={`Interval held the truth on all ${study.days} days in ${pct(c.designs.switchback.covers)} of tests`} band={c.designs.switchback.example} truth={c.truth} kind="back" />
      </div>
    </section>
  );
}

function Chart({ title, note, band, truth, kind }: { title: string; note: string; band: Band; truth: number; kind: string }) {
  const [day, setDay] = useState<number | null>(null);
  const [mid, low, high] = band;
  const W = 600, H = 260, L = 44, B = 26, top = 0.14, bottom = -0.06;
  const x = (i: number) => L + (i / (mid.length - 1)) * (W - L - 8);
  const y = (v: number) => ((top - Math.min(top, Math.max(bottom, v))) / (top - bottom)) * (H - B - 8) + 8;
  const area = useMemo(
    () => high.map((v, i) => `${x(i)},${y(v ?? top)}`).concat(low.map((v, i) => `${x(i)},${y(v ?? bottom)}`).reverse()).join(" "),
    [band],
  );
  return (
    <figure>
      <figcaption><b>{title}</b> {day === null ? "One test, day by day" : `Day ${day + 1}: ${low[day] === null ? "no limits yet" : `${(low[day]! * 100).toFixed(1)} to ${(high[day]! * 100).toFixed(1)}`}, estimate ${(mid[day]! * 100).toFixed(1)}`}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title}. ${note}`} onPointerLeave={() => setDay(null)}
        onPointerMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          const i = Math.round((((e.clientX - r.left) / r.width) * W - L) / ((W - L - 8) / (mid.length - 1)));
          setDay(Math.min(mid.length - 1, Math.max(0, i)));
        }}>
        {[-0.05, 0, 0.05, 0.1].map((v) => (
          <g key={v}>
            <line x1={L} x2={W} y1={y(v)} y2={y(v)} className={v ? "grid" : "zero"} />
            <text x={L - 8} y={y(v) + 5} textAnchor="end">{v > 0 ? "+" : ""}{Math.round(v * 100)}</text>
          </g>
        ))}
        <polygon points={area} className={`band ${kind}`} />
        <polyline points={mid.map((v, i) => `${x(i)},${y(v)}`).join(" ")} className={`mid ${kind}`} />
        <line x1={L} x2={W} y1={y(truth)} y2={y(truth)} className="truth" />
        <text x={W - 6} y={y(top) + 12} textAnchor="end" className="tag">dashed: true effect</text>
        {day !== null && <line x1={x(day)} x2={x(day)} y1={8} y2={H - B} className="zero" />}
        {[1, 7, 14, 21, 28].map((d) => <text key={d} x={x(d - 1)} y={H - 6} textAnchor="middle">{d === 1 ? "day 1" : d}</text>)}
      </svg>
      <p>{note}.</p>
    </figure>
  );
}

function Price({ study }: { study: Study }) {
  const lifts = [...new Set(study.speed.map((s) => s.lift))];
  const real = study.cities.at(-1)!.truth;
  const hours = [...new Set(study.blocks.map((b) => b.hours))];
  const skips = [...new Set(study.blocks.map((b) => b.skip))];
  const cell = (lift: number, design: string) => {
    const s = study.speed.find((v) => v.lift === lift && v.design === design)!;
    return s.found > 0.99 ? `${s.days} days` : `${s.days} days, missed in ${pct(1 - s.found)}`;
  };
  return (
    <section className="split">
      <div>
        <h2>The switchback is slower</h2>
        <p>Half of all tests had found the effect by this day, in a city with 50 drivers. Splitting riders is faster, but its estimate is too high.</p>
        <table>
          <thead><tr><th>Change raises the odds of booking by</th><th>Riders split</th><th>Switchback</th></tr></thead>
          <tbody>{lifts.map((l) => <tr key={l}><td>{pct(l)}</td><td>{cell(l, "riders")}</td><td>{cell(l, "switchback")}</td></tr>)}</tbody>
        </table>
      </div>
      <div>
        <h2>Leave out the start of each block</h2>
        <p>Drivers are still busy with the last block's rides. The true effect here is +{(real * 100).toFixed(1)}; short blocks with nothing left out report too much.</p>
        <table>
          <thead><tr><th>Block</th>{skips.map((s) => <th key={s}>{s ? `skip ${s} h` : "skip none"}</th>)}</tr></thead>
          <tbody>
            {hours.map((h) => (
              <tr key={h}>
                <td>{h} h</td>
                {skips.map((s) => {
                  const b = study.blocks.find((v) => v.hours === h && v.skip === s);
                  return <td key={s} className={b && b.estimate > real * 1.12 ? "off" : ""}>{b ? `+${(b.estimate * 100).toFixed(1)}` : "–"}</td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Email({ email }: { email: NonNullable<Study["email"]> }) {
  const [gap, low, high] = email.effect.gap as [number, number, number];
  return (
    <section>
      <h2>The same thing happens with real customers</h2>
      <p>
        In a 2008 trial with {email.customers.toLocaleString("en-IN")} customers, {email.arms.none.toLocaleString("en-IN")} got no email. Split those at random into two
        groups that were treated alike, and any difference is luck. Checked 14 times:
      </p>
      <div className="real">
        {([["Visits", email.visit], ["Money spent", email.spend]] as const).map(([name, v]) => (
          <div key={name}>
            <h3>{name}</h3>
            <p><b className="big">{pct(v.textbook!, 1)}</b> of splits fooled the textbook interval</p>
            <p><b className="big ok">{pct(v.anytime!, 1)}</b> fooled the safe one</p>
          </div>
        ))}
        <div>
          <h3>The real effect</h3>
          <p>
            The men's email raised visits from {pct(email.effect.none, 1)} to {pct(email.effect.men, 1)}: +{(gap * 100).toFixed(1)} points, and at least +{(low * 100).toFixed(1)} and at most +{(high * 100).toFixed(1)} with the safe interval.
          </p>
          <p>Correcting for past spending, a common way to need fewer people, removed only {pct(email.noise_removed, 2)} of the noise here.</p>
        </div>
      </div>
      <p className="soft">The order in which customers arrived is not in the data, so it is shuffled. Source: MineThatData email challenge.</p>
    </section>
  );
}

"""A shared, reversible map between reference seconds and physical simulation seconds."""
import math

from .common import GateError


class ReferenceClock:
    def __init__(self, duration, segments=()):
        self.duration = float(duration)
        self.segments = []
        self.intervals = []
        delay = 0.
        for segment in segments:
            if not isinstance(segment, dict) or set(segment) != {'start_s', 'end_s', 'duration_scale'}:
                raise GateError('expected_slowdown_start_end_and_duration_scale')
            a, b, scale = (segment[key] for key in ('start_s', 'end_s', 'duration_scale'))
            if not all(type(x) in (int, float) and math.isfinite(x) for x in (a, b, scale)):
                raise GateError('nonfinite_slowdown')
            if not (0 <= a < b <= self.duration and scale >= 1):
                raise GateError('slowdown_outside_reference_or_scale_below_one')
            if self.segments and a < self.segments[-1]['end_s']:
                raise GateError('slowdowns_must_be_ordered_and_disjoint')
            extra = (b-a)*(scale-1)
            begin, end = a+delay, b+delay+extra
            if not math.isfinite(end):
                raise GateError('slowdown_duration_overflow')
            self.intervals.append((a, b, begin, end, extra))
            self.segments.append(dict(start_s=float(a), end_s=float(b), duration_scale=float(scale)))
            delay += extra
        self.end_s = self.duration + delay

    def at(self, actual):
        """Invert a smooth time stretch. Speed and acceleration match at both joins."""
        delay = 0.
        for a, b, begin, end, extra in self.intervals:
            if actual <= begin:
                break
            if actual < end and extra > 0:
                width = b-a
                elapsed = actual-begin
                lo, hi = 0., 1.
                for _ in range(52):
                    u = (lo+hi)*.5
                    smooth = u**3 * (10+u*(-15+6*u))
                    if width*u+extra*smooth < elapsed:
                        lo = u
                    else:
                        hi = u
                return a+width*((lo+hi)*.5)
            delay += extra
        return min(self.duration, max(0., actual-delay))

    def reference_at_actual(self,actual):return self.at(actual)

    def actual_at_reference(self,reference,side='earliest'):
        if side not in ('earliest','latest'):raise GateError('unknown_inverse_side')
        r=float(reference)
        if not math.isfinite(r) or not 0<=r<=self.duration:raise GateError('inverse_clock_query_outside_window')
        delay=0.
        for a,b,begin,end,extra in self.intervals:
            if r<=a:break
            if r<b:
                u=(r-a)/(b-a);return r+delay+extra*u**3*(10+u*(-15+6*u))
            delay+=extra
        return r+delay

    def branch(self, changes, actual):
        """Preserve history and any in-flight ramp. An explicit list sets future ramps."""
        if changes is None:
            return self
        if not isinstance(changes, list):
            raise GateError('slowdowns_must_be_a_list')
        requested = ReferenceClock(self.duration, changes)
        progress = self.at(actual)
        # Clock knots and native ticks can differ by floating-point roundoff.
        locked = [s for s in self.segments if s['start_s'] < progress-1e-12]
        future = []
        for segment in requested.segments:
            if segment in locked:
                continue
            if segment['start_s'] < progress-1e-12:
                raise GateError('cannot_retime_executed_reference')
            future.append(segment)
        return ReferenceClock(self.duration, locked+future)


class ClockPlan:
    """Versioned monotone piecewise-linear shared reference clock, including holds.

    Absolute times are retained when slicing, so a tail never restarts its clock.
    The generalized inverse explicitly selects the first or last time of a hold.
    """
    schema = 'trajectory.clock_plan.v2'
    rounding_version = 'floor-start-ceil-end-tolerance-1e-10-v1'

    def __init__(self, segments, *, clock_id=None, parent_clock_ref=None,
                 frozen_prefix_end_actual_s=None, frozen_prefix_end_reference_s=None,
                 duration_bounds=None):
        from .common import digest
        self.segments=[]
        keys={'actual_start_s','actual_end_s','reference_start_s','reference_end_s'}
        for row in segments:
            if not isinstance(row,dict) or set(row)!=keys:raise GateError('invalid_clock_segment')
            s={k:float(v) for k,v in row.items()}
            if not all(math.isfinite(x) for x in s.values()):raise GateError('nonfinite_clock')
            a,b,r,t=(s[k] for k in ('actual_start_s','actual_end_s','reference_start_s','reference_end_s'))
            if a<0 or b<a or r<0 or t<r or (b==a and t!=r):raise GateError('nonmonotone_clock')
            if self.segments:
                p=self.segments[-1]
                if abs(a-p['actual_end_s'])>1e-10 or abs(r-p['reference_end_s'])>1e-10:raise GateError('discontinuous_clock')
            self.segments.append(s)
        if not self.segments:raise GateError('empty_clock_requires_boundary')
        self._ends=[s['actual_end_s'] for s in self.segments]
        self.begin_s=self.segments[0]['actual_start_s'];self.end_s=self.segments[-1]['actual_end_s']
        self.duration=self.segments[-1]['reference_end_s']
        self.parent_clock_ref=parent_clock_ref
        self.frozen_prefix_end_actual_s=self.begin_s if frozen_prefix_end_actual_s is None else float(frozen_prefix_end_actual_s)
        self.frozen_prefix_end_reference_s=self.segments[0]['reference_start_s'] if frozen_prefix_end_reference_s is None else float(frozen_prefix_end_reference_s)
        if abs(self.at(self.frozen_prefix_end_actual_s)-self.frozen_prefix_end_reference_s)>1e-9:raise GateError('frozen_clock_boundary_mismatch')
        self.duration_bounds=duration_bounds or {'min_s':self.end_s-self.begin_s,'max_s':self.end_s-self.begin_s}
        if not (0<=self.duration_bounds['min_s']<=self.end_s-self.begin_s<=self.duration_bounds['max_s']):raise GateError('clock_duration_bounds')
        self.clock_id=clock_id or 'clock_'+digest(self.segments)[:24]

    @classmethod
    def from_samples(cls,actual,reference,**kwargs):
        if len(actual)!=len(reference) or not len(actual):raise GateError('clock_sample_layout')
        act=[float(a) for a in actual]
        ref=[float(r) for r in reference]
        if not all(math.isfinite(x) for x in act) or not all(math.isfinite(x) for x in ref):
            raise GateError('nonfinite_clock')
        n=len(act)
        if act[0]<0 or ref[0]<0:raise GateError('nonmonotone_clock')
        if n==1:
            return cls([dict(actual_start_s=act[0],actual_end_s=act[0],reference_start_s=ref[0],reference_end_s=ref[0])],**kwargs)
        for i in range(n-1):
            a0,a1,r0,r1=act[i],act[i+1],ref[i],ref[i+1]
            if a1<a0 or r1<r0 or (a1==a0 and r1!=r0):raise GateError('nonmonotone_clock')
        u_act=[act[0]];u_ref=[ref[0]]
        for i in range(1,n):
            if act[i]!=u_act[-1] or ref[i]!=u_ref[-1]:
                u_act.append(act[i]);u_ref.append(ref[i])
        m=len(u_act)
        if m==1:
            return cls([dict(actual_start_s=u_act[0],actual_end_s=u_act[0],reference_start_s=u_ref[0],reference_end_s=u_ref[0])],**kwargs)
        # Merge consecutive collinear / constant-rate segments using an exact O(1)
        # slope-corridor test (interpolation error <= 5e-13 s) + step-rate continuity.
        eps=5e-13
        rate_tol=1e-9
        rows=[]
        s=0
        while s<m-1:
            a_s,r_s=u_act[s],u_ref[s]
            e=s+1
            da=u_act[e]-a_s
            dr=u_ref[e]-r_s
            lo_slope=(dr-eps)/da
            hi_slope=(dr+eps)/da
            k=e+1
            while k<m:
                a_k,r_k=u_act[k],u_ref[k]
                da_k=a_k-a_s
                dr_k=r_k-r_s
                chord_rate=dr_k/da_k
                if chord_rate<lo_slope or chord_rate>hi_slope:
                    break
                step_rate=(r_k-u_ref[k-1])/(a_k-u_act[k-1])
                if abs(step_rate-chord_rate)>rate_tol*max(1.0,abs(chord_rate)):
                    break
                new_lo=(dr_k-eps)/da_k
                new_hi=(dr_k+eps)/da_k
                if new_lo>hi_slope or new_hi<lo_slope:
                    break
                if new_lo>lo_slope:lo_slope=new_lo
                if new_hi<hi_slope:hi_slope=new_hi
                e=k
                k+=1
            rows.append(dict(actual_start_s=a_s,actual_end_s=u_act[e],reference_start_s=r_s,reference_end_s=u_ref[e]))
            s=e
        return cls(rows,**kwargs)

    def at(self,actual):return self.reference_at_actual(actual)

    def reference_at_actual(self,actual):
        x=float(actual)
        if not math.isfinite(x):raise GateError('nonfinite_clock_query')
        # A loaded compiled clock is defined on this complete window only. Small
        # native repeated-addition error is tolerated at its exact endpoints.
        if x<self.begin_s-1e-7 or x>self.end_s+1e-7:raise GateError('clock_query_outside_window')
        import bisect
        s=self.segments[min(len(self.segments)-1,bisect.bisect_left(self._ends,x))]
        a,b=s['actual_start_s'],s['actual_end_s']
        r,t=s['reference_start_s'],s['reference_end_s']
        if a==r and b==t:return min(t,max(r,x))
        u=0 if b==a else min(1,max(0,(x-a)/(b-a)))
        return r+u*(t-r)

    def actual_at_reference(self,reference,side='earliest'):
        if side not in ('earliest','latest'):raise GateError('unknown_inverse_side')
        x=float(reference);choices=[]
        for s in self.segments:
            r,t=s['reference_start_s'],s['reference_end_s'];a,b=s['actual_start_s'],s['actual_end_s']
            if r-1e-10<=x<=t+1e-10:
                if t==r:choices.extend([a,b])
                else:choices.append(a+min(1,max(0,(x-r)/(t-r)))*(b-a))
        if not choices:raise GateError('inverse_clock_query_outside_window')
        return min(choices) if side=='earliest' else max(choices)

    def step_window(self,reference_start,reference_end,dt,actual_origin=0):
        if not math.isfinite(dt) or dt<=0:raise GateError('invalid_clock_dt')
        a=(self.actual_at_reference(reference_start,'earliest')-actual_origin)/dt
        b=(self.actual_at_reference(reference_end,'latest')-actual_origin)/dt
        return math.floor(a+1e-10),math.ceil(b-1e-10)

    def slice(self,actual_start,actual_end=None):
        end=self.end_s if actual_end is None else float(actual_end);start=float(actual_start)
        if not self.begin_s<=start<=end<=self.end_s:raise GateError('invalid_clock_slice')
        knots=[start]+[s['actual_end_s'] for s in self.segments if start<s['actual_end_s']<end]
        if end>start:knots.append(end)
        return ClockPlan.from_samples(knots,[self.at(x) for x in knots],parent_clock_ref={'sha256':self.digest()})

    def extend(self,segments,*,duration_bounds=None):
        extension=ClockPlan(segments)
        if abs(extension.begin_s-self.end_s)>1e-10 or abs(extension.at(extension.begin_s)-self.duration)>1e-10:raise GateError('clock_extension_boundary')
        return ClockPlan(self.segments+extension.segments,parent_clock_ref={'sha256':self.digest()},
            frozen_prefix_end_actual_s=self.end_s,frozen_prefix_end_reference_s=self.duration,duration_bounds=duration_bounds)

    def integration_weights(self,actual_samples,measure='reference'):
        if measure not in ('actual','reference'):raise GateError('unknown_integration_measure')
        values=[float(x) if measure=='actual' else self.at(x) for x in actual_samples]
        return [b-a for a,b in zip(values[:-1],values[1:])]

    def branch(self,changes,actual):
        if changes is not None:raise GateError('compiled_clock_cannot_use_legacy_slowdowns')
        return self

    def to_dict(self):
        value=dict(schema=self.schema,clock_id=self.clock_id,parent_clock_ref=self.parent_clock_ref,
            frozen_prefix_end_actual_s=self.frozen_prefix_end_actual_s,frozen_prefix_end_reference_s=self.frozen_prefix_end_reference_s,
            segments=self.segments,duration_bounds=self.duration_bounds,interpolation='piecewise_linear',rounding_version=self.rounding_version)
        from .common import digest
        value['digest']=digest(value);return value

    def digest(self):return self.to_dict()['digest']

    @classmethod
    def from_dict(cls,value):
        from trajectory_protocol.commands import CLOCK_SCHEMA
        from trajectory_protocol.validation import validate
        validate(value,CLOCK_SCHEMA)
        from .common import digest
        allowed={'schema','clock_id','parent_clock_ref','frozen_prefix_end_actual_s','frozen_prefix_end_reference_s','segments','duration_bounds','interpolation','rounding_version','digest'}
        if set(value)!=allowed or value['schema']!=cls.schema or value['interpolation']!='piecewise_linear' or value['rounding_version']!=cls.rounding_version:raise GateError('unsupported_clock_schema')
        fields={key:item for key,item in value.items() if key!='digest'}
        if digest(fields)!=value['digest']:
            # Batch storage canonically prints integral floats as integers.
            # Constructor-defined segment endpoints and frozen cursors are
            # always floats. Restore those types before checking the same hash.
            from itertools import product
            fields['segments']=[{unit:float(seconds) for unit,seconds in row.items()} for row in fields['segments']]
            for key in ('frozen_prefix_end_actual_s','frozen_prefix_end_reference_s'):
                fields[key]=float(fields[key])
            bounds=fields['duration_bounds']
            alternatives=[(seconds,float(seconds)) if type(seconds) is int and float(seconds)==seconds
                          else (seconds,) for seconds in bounds.values()]
            for restored in product(*alternatives):
                fields['duration_bounds']=dict(zip(bounds,restored))
                if digest(fields)==value['digest']:break
            else:raise GateError('clock_digest_mismatch')
        return cls(fields['segments'],**{k:fields[k] for k in ('clock_id','parent_clock_ref','frozen_prefix_end_actual_s','frozen_prefix_end_reference_s','duration_bounds')})

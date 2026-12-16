using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;

internal static class Vectors {
    public static double Dot(double[] a, double[] b) {
        double sum=0;
        for (int i=0;i<a.Length;++i) sum+=a[i]*b[i];
        return sum;
    }
    public static double Norm(double[] a) { return Math.Sqrt(Dot(a,a)); }
    public static void PlainProposal(double[] z,double[] residual,double[] proposal) {
        for(int i=0;i<z.Length;++i) proposal[i]=z[i]-residual[i];
    }
}

internal sealed class AndersonHistory {
    private sealed class Difference {
        public readonly double[] Y, DeltaMap;
        public double SNormSquared;
        public Difference(int n) { Y=new double[n]; DeltaMap=new double[n]; }
    }
    private readonly List<Difference> columns=new List<Difference>();
    private readonly int memory;
    private readonly double rho;
    private readonly double[] previousZ, previousG;
    private readonly int chunks;
    private readonly double[,] cachedGram;
    public AndersonHistory(int n,int m,double regularization,int workers=1) {
        if (m<1 || regularization<=0) throw new ArgumentException("Invalid Anderson parameters.");
        memory=m; rho=regularization;
        previousZ=new double[n]; previousG=new double[n];
        chunks=Math.Max(1,Math.Min(workers,n/32768));
        cachedGram=new double[m,m];
    }
    private void Blocks(Action<int,int,int> action) {
        int n=previousZ.Length;
        if(chunks==1) { action(0,0,n); return; }
        Parallel.For(0,chunks,i=>action(i,i*n/chunks,(i+1)*n/chunks));
    }
    private double Dot(double[] a,double[] b) {
        if(chunks==1) return Vectors.Dot(a,b);
        var parts=new double[chunks];
        Blocks((c,lo,hi)=>{
            double sum=0;
            for(int i=lo;i<hi;++i) sum+=a[i]*b[i];
            parts[c]=sum;
        });
        double total=0;
        foreach(double v in parts) total+=v;
        return total;
    }
    public void Remember(double[] z,double[] g) {
        Array.Copy(z,previousZ,z.Length);
        Array.Copy(g,previousG,g.Length);
    }
    public void Add(double[] z,double[] g) {
        Difference col;
        if (columns.Count==memory) {
            col=columns[0]; columns.RemoveAt(0);
            for(int i=0;i<memory-1;++i)
                for(int j=0;j<=i;++j) cachedGram[i,j]=cachedGram[i+1,j+1];
        } else col=new Difference(z.Length);
        var sums=new double[chunks];
        Blocks((block,lo,hi)=>{
            double sq=0;
            for (int i=lo;i<hi;++i) {
                double s=z[i]-previousZ[i], y=g[i]-previousG[i];
                col.Y[i]=y; col.DeltaMap[i]=s-y; sq+=s*s;
                previousZ[i]=z[i]; previousG[i]=g[i];
            }
            sums[block]=sq;
        });
        col.SNormSquared=0;
        foreach(double value in sums) col.SNormSquared+=value;
        columns.Add(col);
        int last=columns.Count-1;
        for(int j=0;j<=last;++j) cachedGram[last,j]=Dot(col.Y,columns[j].Y);
    }
    // Ridge-regularized type-II Anderson, Heng et al., eqs. (19)-(22).
    // Tz - Delta(Tz) * coeff equals the affine combination of stored T images.
    public void Propose(double[] z,double[] g,double[] output,double[] modelResidual=null) {
        int m=columns.Count;
        var gram=new double[m,m];
        var rhs=new double[m];
        double scale=0;
        for (int i=0;i<m;++i) {
            Difference ci=columns[i];
            for (int j=0;j<=i;++j) gram[i,j]=cachedGram[i,j];
            rhs[i]=Dot(ci.Y,g);
            scale+=gram[i,i]+ci.SNormSquared;
        }
        if (scale==0) {  // Constant history: minimum-norm coefficients are zero.
            Vectors.PlainProposal(z,g,output);
            if (modelResidual!=null) Array.Copy(g,modelResidual,g.Length);
            return;
        }
        double ridge=rho*scale;
        for (int i=0;i<m;++i) {
            gram[i,i]+=ridge;
            for (int j=0;j<=i;++j) {
                double value=gram[i,j];
                for (int k=0;k<j;++k) value-=gram[i,k]*gram[j,k];
                gram[i,j]=j==i ? Math.Sqrt(value) : value/gram[j,j];
            }
        }
        for (int i=0;i<m;++i) {
            for (int j=0;j<i;++j) rhs[i]-=gram[i,j]*rhs[j];
            rhs[i]/=gram[i,i];
        }
        for (int i=m-1;i>=0;--i) {
            for (int j=i+1;j<m;++j) rhs[i]-=gram[j,i]*rhs[j];
            rhs[i]/=gram[i,i];
        }
        Blocks((block,lo,hi)=>{
            for(int i=lo;i<hi;++i) output[i]=z[i]-g[i];
            if(modelResidual!=null) Array.Copy(g,lo,modelResidual,lo,hi-lo);
            for (int j=0;j<m;++j) {
                double[] d=columns[j].DeltaMap;
                for (int i=lo;i<hi;++i) output[i]-=rhs[j]*d[i];
                if (modelResidual!=null) {
                    double[] y=columns[j].Y;
                    for (int i=lo;i<hi;++i) modelResidual[i]-=rhs[j]*y[i];
                }
            }
        });
    }
}

internal sealed class SolveResult {
    public int Maps, Accepted, Rejected;
    public double RelativeResidual, AbsoluteResidual, Elapsed, Objective;
    public bool Passed;
    public double[] Primal;
}

internal static class TvSolver {
    public const double Ridge=1e-6, SafeguardScale=1, SafeguardPower=0.1;
    public static SolveResult Solve(TvProblem problem,int memory,double tol,int maxMaps,
                                    TextWriter diagnostic=null, double safeguard=SafeguardScale) {
        if (tol<=0 || maxMaps<1 || memory<0 || safeguard<=0) throw new ArgumentException("Invalid solver settings.");
        var watch=Stopwatch.StartNew();
        int n=problem.Length;
        double[] z=(double[])problem.Observed.Clone(), result=new double[n], g=new double[n];
        AndersonHistory history=memory>0?new AndersonHistory(n,memory,Ridge,problem.Threads):null;
        var run=new SolveResult();
        byte[] lastPattern=null;
        double baseline=0;
        for (int k=0;k<maxMaps;++k) {
            problem.Map(z,g);
            ++run.Maps;
            run.AbsoluteResidual=Vectors.Norm(g);
            if (k==0) baseline=run.AbsoluteResidual;
            run.RelativeResidual=baseline==0?0:run.AbsoluteResidual/baseline;
            run.Passed=run.RelativeResidual<=tol;
            if (run.Passed || run.Maps==maxMaps) break;
            bool canTry=history!=null && k>0;
            bool accept=canTry && run.RelativeResidual<=safeguard*Math.Pow(run.Accepted+1,-1-SafeguardPower);
            bool sample=diagnostic!=null && canTry && (k<=3 || (k & (k-1))==0 || k%50==0);
            double[] model=sample ? new double[n] : null;
            if (canTry) history.Add(z,g);
            if (canTry && (accept || sample)) history.Propose(z,g,result,model);
            if (diagnostic!=null) {
                byte[] current=problem.FusedEdges();
                if (sample) {
                    int changed=0;
                    for(int j=0;j<n;++j) {
                        int bits=current[j]^lastPattern[j];
                        changed+=(bits&1)+((bits>>1)&1);
                    }
                    var ordinary=new double[n]; var trialResidual=new double[n];
                    Vectors.PlainProposal(z,g,ordinary);
                    problem.Map(ordinary,trialResidual); double plain=Vectors.Norm(trialResidual);
                    problem.Map(result,trialResidual); double aa=Vectors.Norm(trialResidual);
                    double changedFraction=changed/(2.0*problem.N*(problem.N-1));
                    diagnostic.WriteLine(string.Join(",",k,run.Accepted,accept,run.RelativeResidual.ToString("R"),
                        changedFraction.ToString("R"),(Vectors.Norm(model)/baseline).ToString("R"),
                        (plain/baseline).ToString("R"),(aa/baseline).ToString("R"),
                        plain==0?"":(aa/plain).ToString("R")));
                }
                lastPattern=current;
            }
            if (history!=null && k==0) history.Remember(z,g);
            if (canTry) {
                if (accept) ++run.Accepted; else ++run.Rejected;
            }
            if (!accept) Vectors.PlainProposal(z,g,result);
            double[] tmp=z; z=result; result=tmp;
        }
        watch.Stop();
        run.Elapsed=watch.Elapsed.TotalSeconds;
        run.Primal=(double[])problem.X.Clone();
        run.Objective=problem.Objective(run.Primal);
        return run;
    }
}

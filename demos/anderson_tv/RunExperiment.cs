using System;
using System.Globalization;
using System.Threading;

internal static class RunExperiment {
    private static void Near(double x,double y,double tol,string what) {
        if (!(Math.Abs(x-y)<=tol)) throw new Exception(what+": "+x+" versus "+y);
    }
    private static void Test() {
        // The dual KKT conditions uniquely certify the exact 1D-TV proximal point.
        var rng=new Random(1234);
        foreach (int len in new int[]{1,2,3,7,32,101}) {
            foreach(double w in new double[]{0.001,0.4,2,500}) {
                for(int rep=0;rep<12;++rep) {
                    var v=new double[len+3]; var y=new double[len+3];
                    for(int i=0;i<len;++i) v[1+i]=rep%2==0?rng.Next(-4,5):3*rng.NextDouble()-1.5;
                    TvProblem.ProxLine(v,y,1,len,w);
                    double dual=0;
                    for(int i=1;i<len;++i) {
                        dual+=y[i]-v[i];
                        if(Math.Abs(dual)>w+1e-10) throw new Exception("1D dual feasibility");
                        double d=y[i+1]-y[i];
                        if(Math.Abs(d)>1e-10) Near(dual,w*Math.Sign(d),1e-10,"1D complementarity");
                    }
                    Near(dual+y[len]-v[len],0,1e-10,"1D stationarity at last pixel");
                }
            }
        }
        Console.WriteLine("PASS 288 open-chain 1D-TV proximal problems against dual KKT conditions");
        var tiny=new TvProblem(2,0,1,1,1,1);
        tiny.Observed[3]=4;
        var tmp=new double[4]; var rowThenCol=new double[4];
        tiny.ProxRows(tiny.Observed,tmp,1); tiny.ProxCols(tmp,rowThenCol,1);
        double[] composition={0.5,1,0.5,2};
        for(int j=0;j<4;++j) Near(rowThenCol[j],composition[j],1e-12,"four-pixel composition");
        double[] optimum={2.0/3,2.0/3,2.0/3,2};
        foreach(int m in new int[]{0,3}) {
            var result=TvSolver.Solve(tiny,m,1e-10,500);
            if(!result.Passed) throw new Exception("four-pixel solver failed");
            for(int j=0;j<4;++j) Near(result.Primal[j],optimum[j],2e-9,"four-pixel optimum");
        }
        Console.WriteLine("PASS row/column one-pass counterexample and exact joint optimum for both solvers");
        var prob=new TvProblem(31,2,0.012,0.009,1.6,2);
        prob.Generate(574);
        var a=new double[prob.Length]; var b=new double[a.Length]; var ka=new double[a.Length]; var kb=new double[a.Length];
        for(int i=0;i<a.Length;++i) {a[i]=rng.NextDouble();b[i]=rng.NextDouble();}
        prob.Blur(a,ka); prob.Blur(b,kb);
        Near(Vectors.Dot(ka,b),Vectors.Dot(a,kb),1e-11,"K adjoint");
        var ones=new double[a.Length]; for(int i=0;i<a.Length;++i) ones[i]=1;
        prob.Blur(ones,ka); for(int i=0;i<a.Length;++i) Near(ka[i],1,1e-14,"constant preservation");
        var impulse=new double[a.Length]; impulse[0]=1; prob.Blur(impulse,ka);
        for(int i=0;i<prob.N;++i) for(int j=0;j<prob.N;++j)
            Near(ka[i*prob.N+j],i==j && (i<=2 || i>=prob.N-2)?0.2:0,1e-14,"periodic diagonal taps");
        Console.WriteLine("PASS periodic blur stencil, adjoint and constant preservation");
        var history=new AndersonHistory(1,3,1e-6);
        history.Remember(new double[]{0},new double[]{-1});
        history.Add(new double[]{1},new double[]{-0.5});
        var scalar=new double[1]; var model=new double[1];
        history.Propose(new double[]{1},new double[]{-0.5},scalar,model);
        Near(scalar[0],1.5+0.125/(0.25+1.25e-6),1e-13,"regularized AA proposal");
        Near(model[0],-0.5+0.125/(0.25+1.25e-6),1e-13,"regularized AA modeled residual");
        var empty=new TvProblem(8,2,0.01,0.01,1,1);
        var fixedRun=TvSolver.Solve(empty,3,1e-5,100);
        if(!fixedRun.Passed || fixedRun.Maps!=1) throw new Exception("zero-residual initial state");
        var forcedPlain=TvSolver.Solve(prob,3,1e-12,10,null,1e-15);
        var plainBudget=TvSolver.Solve(prob,0,1e-12,10);
        if(forcedPlain.Rejected!=8 || forcedPlain.Accepted!=0) throw new Exception("safeguard fallback branch");
        Near(forcedPlain.RelativeResidual,plainBudget.RelativeResidual,1e-14,"fallback path matches DYS");
        Console.WriteLine("PASS type-II coefficient, initial fixed point, rejected attempts and map counting");
        var plain=TvSolver.Solve(prob,0,1e-5,4000);
        var accel=TvSolver.Solve(prob,3,1e-5,4000);
        if(!plain.Passed || !accel.Passed || accel.Accepted<1) throw new Exception("small deblurring convergence");
        Near(plain.Objective,accel.Objective,1e-5*Math.Max(1,Math.Abs(plain.Objective)),"small objective agreement");
        Console.WriteLine("PASS independent solver paths agree on a nontrivial 31x31 deblurring instance; map evaluations "+
                          plain.Maps+" vs "+accel.Maps+", objectives "+plain.Objective.ToString("G9")+" vs "+accel.Objective.ToString("G9"));
    }
    public static int Main(string[] args) {
        Thread.CurrentThread.CurrentCulture=CultureInfo.InvariantCulture;
        if (args.Length==1 && args[0]=="test") { Test(); return 0; }
        if (args.Length!=9) throw new ArgumentException("benchmark|diagnostic size repeats max_maps tol seed threads memory radius");
        string mode=args[0]; int n=int.Parse(args[1]), repeats=int.Parse(args[2]), cap=int.Parse(args[3]);
        double tol=double.Parse(args[4]); int seed=int.Parse(args[5]), threads=int.Parse(args[6]);
        int memory=int.Parse(args[7]), radius=int.Parse(args[8]);
        if(memory<1 || repeats<1 || (mode!="benchmark" && mode!="diagnostic")) throw new ArgumentException("Bad experiment options.");
        var problem=new TvProblem(n,radius,0.012,0.009,1.6,threads);
        problem.Generate(seed);
        if(mode=="diagnostic") {
            Console.WriteLine("index,accepted_before,accepted,relative_residual,fused_changes_fraction,modeled_relative_residual,plain_next_relative_residual,aa_next_relative_residual,aa_over_plain");
            TvSolver.Solve(problem,memory,tol,cap,Console.Out);
            return 0;
        }
        // Warm the actual dimensions, threadpool, map and Anderson code paths.
        TvSolver.Solve(problem,0,1e-15,4);
        TvSolver.Solve(problem,memory,1e-15,Math.Max(memory+2,5));
        Console.WriteLine("size,seed,blur_width,lambda_row,lambda_column,gamma,method,memory,aa_ridge,safeguard_D,safeguard_epsilon,threads,repeat,order,max_maps,tolerance,passed,map_calls,row_prox_calls,column_prox_calls,gradient_calls,aa_accepted,aa_rejected,relative_residual,absolute_residual,objective,seconds");
        for(int r=0;r<repeats;++r) for(int order=0;order<2;++order) {
            int m=(r+order)%2==0?0:memory;
            GC.Collect(); GC.WaitForPendingFinalizers(); GC.Collect();
            var result=TvSolver.Solve(problem,m,tol,cap);
            Console.WriteLine(string.Join(",",n,seed,2*radius+1,problem.LambdaRow,problem.LambdaCol,
                problem.Gamma,m==0?"DYS":"AA-DYS",m,TvSolver.Ridge,TvSolver.SafeguardScale,
                TvSolver.SafeguardPower,threads,r+1,order+1,cap,tol,result.Passed,result.Maps,result.Maps,
                result.Maps,result.Maps,result.Accepted,result.Rejected,result.RelativeResidual.ToString("R"),
                result.AbsoluteResidual.ToString("R"),result.Objective.ToString("R"),result.Elapsed.ToString("R")));
            Console.Out.Flush();
        }
        return 0;
    }
}

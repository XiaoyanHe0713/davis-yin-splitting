using System;
using System.Threading.Tasks;

// All images are square row-major double arrays. TV has open boundaries.
internal sealed class TvProblem {
    public readonly int N, Length, Radius, Threads;
    public readonly double LambdaRow, LambdaCol, Gamma;
    public readonly double[] Observed;
    private readonly ParallelOptions workers;
    private readonly double[] transposed, colResult, blurred, gradient, reflected;
    public readonly double[] X, Y;

    public TvProblem(int n, int radius, double lambdaRow, double lambdaCol,
                     double gamma, int threads) {
        if (n < 2 || radius < 0 || 2*radius+1 > n || lambdaRow <= 0 || lambdaCol <= 0 ||
            gamma <= 0 || gamma >= 2 || threads < 1) throw new ArgumentException("Invalid problem parameters.");
        N=n; Length=n*n; Radius=radius; Threads=threads; LambdaRow=lambdaRow; LambdaCol=lambdaCol; Gamma=gamma;
        workers=new ParallelOptions { MaxDegreeOfParallelism=threads };
        Observed=new double[Length]; transposed=new double[Length]; colResult=new double[Length];
        blurred=new double[Length]; gradient=new double[Length]; reflected=new double[Length];
        X=new double[Length]; Y=new double[Length];
    }

    public void Generate(int seed) {
        var truth=new double[Length];
        for (int i=0; i<N; ++i) for (int j=0; j<N; ++j) {
            double u=(j+0.5)/N, v=(i+0.5)/N;
            double value=0.12;
            if (0.08<u && u<0.59 && 0.12<v && v<0.47) value=0.78;
            if (Math.Pow(u-0.68,2)+Math.Pow(v-0.58,2)<0.21*0.21) value=0.54;
            if (0.13<u && u<0.43 && 0.56<v && v<0.88)
                value=0.27+0.34*(((int)(80*u))%2);
            if (Math.Abs(v+0.63*u-0.94)<0.013 && 0.42<u && u<0.9) value=0.92;
            truth[i*N+j]=value;
        }
        Blur(truth, Observed);
        // Specified xorshift32 + Box-Muller gives platform-independent seeded noise.
        uint state=unchecked((uint)seed); if (state==0) state=0x9e3779b9;
        for (int k=0; k<Length; k+=2) {
            double mag=0.018*Math.Sqrt(-2*Math.Log(Uniform(ref state)));
            double angle=2*Math.PI*Uniform(ref state);
            Observed[k]+=mag*Math.Cos(angle);
            if (k+1<Length) Observed[k+1]+=mag*Math.Sin(angle);
        }
    }
    private static double Uniform(ref uint state) {
        state^=state<<13; state^=state>>17; state^=state<<5;
        return (state+0.5)/4294967296.0;
    }
    // Uniform, centered diagonal motion blur with periodic wrap. The kernel is
    // symmetric, hence K*=K, and ||K||=1 by the triangle inequality and K1=1.
    public void Blur(double[] src, double[] dst) {
        int width=2*Radius+1;
        Parallel.For(0,N,workers,i=>{
            int row=i*N;
            Array.Clear(dst,row,N);
            for (int shift=-Radius; shift<=Radius; ++shift) {
                int sourceRow=((i+shift+N)%N)*N;
                int offset=(shift+N)%N, split=N-offset;
                for (int j=0; j<split; ++j) dst[row+j]+=src[sourceRow+j+offset];
                for (int j=split; j<N; ++j) dst[row+j]+=src[sourceRow+j-split];
            }
            for (int j=0; j<N; ++j) dst[row+j]/=width;
        });
    }

    // Open 1D TV proximal map, using the lower/upper running envelopes
    // of Condat's direct algorithm. All calls are on contiguous lines.
    public static void ProxLine(double[] source, double[] target, int start, int length, double weight) {
        int last=start+length-1, first=start, k=start, lastLow=start, lastHigh=start;
        double low=source[start]-weight, high=source[start]+weight;
        double lowSlack=weight, highSlack=-weight;
        while (true) {
            if (k==last) {
                if (lowSlack<0) {
                    for (; first<=lastLow; ++first) target[first]=low;
                    k=lastLow=first;
                    low=source[k]; lowSlack=weight; highSlack=low+weight-high;
                } else if (highSlack>0) {
                    for (; first<=lastHigh; ++first) target[first]=high;
                    k=lastHigh=first;
                    high=source[k]; highSlack=-weight; lowSlack=high-weight-low;
                } else {
                    low+=lowSlack/(k-first+1);
                    for (; first<=k; ++first) target[first]=low;
                    return;
                }
            } else if (lowSlack+source[k+1]-low < -weight) {
                for (; first<=lastLow; ++first) target[first]=low;
                k=lastLow=lastHigh=first;
                low=source[k]; high=low+2*weight; lowSlack=weight; highSlack=-weight;
            } else if (highSlack+source[k+1]-high > weight) {
                for (; first<=lastHigh; ++first) target[first]=high;
                k=lastLow=lastHigh=first;
                high=source[k]; low=high-2*weight; lowSlack=weight; highSlack=-weight;
            } else {
                ++k;
                lowSlack+=source[k]-low;
                highSlack+=source[k]-high;
                if (lowSlack>=weight) {
                    low+=(lowSlack-weight)/(k-first+1);
                    lowSlack=weight; lastLow=k;
                }
                if (highSlack<=-weight) {
                    high+=(highSlack+weight)/(k-first+1);
                    highSlack=-weight; lastHigh=k;
                }
            }
        }
    }
    public void ProxRows(double[] src,double[] dst,double w) {
        Parallel.For(0,N,workers,i=>ProxLine(src,dst,i*N,N,w));
    }
    private void Transpose(double[] src,double[] dst) {
        const int tile=32;
        Parallel.For(0,(N+tile-1)/tile,workers,block=>{
            int iEnd=Math.Min(N,(block+1)*tile);
            for (int j0=0;j0<N;j0+=tile) {
                int jEnd=Math.Min(N,j0+tile);
                for (int i=block*tile;i<iEnd;++i)
                    for (int j=j0;j<jEnd;++j) dst[j*N+i]=src[i*N+j];
            }
        });
    }
    public void ProxCols(double[] src,double[] dst,double w) {
        Transpose(src,transposed); ProxRows(transposed,colResult,w); Transpose(colResult,dst);
    }
    // First prox of g=column TV, second prox of f=row TV; G=z-Tz=x-y.
    public void Map(double[] z,double[] residual) {
        ProxCols(z,X,Gamma*LambdaCol);
        Blur(X,blurred);
        for (int j=0;j<Length;++j) blurred[j]-=Observed[j];
        Blur(blurred,gradient);
        for (int j=0;j<Length;++j) reflected[j]=2*X[j]-z[j]-Gamma*gradient[j];
        ProxRows(reflected,Y,Gamma*LambdaRow);
        for (int j=0;j<Length;++j) residual[j]=X[j]-Y[j];
    }
    public double Objective(double[] image) {
        Blur(image,blurred);
        double total=0;
        for (int i=0;i<N;++i) for (int j=0;j<N;++j) {
            int k=i*N+j;
            double e=blurred[k]-Observed[k];
            total+=0.5*e*e;
            if (j+1<N) total+=LambdaRow*Math.Abs(image[k+1]-image[k]);
            if (i+1<N) total+=LambdaCol*Math.Abs(image[k+N]-image[k]);
        }
        return total;
    }

    // Two open-edge indicators per pixel: column prox vertical fusions, row
    // prox horizontal fusions. Active patterns are measured on the actual prox outputs.
    public byte[] FusedEdges() {
        var pattern=new byte[Length];
        for (int i=0;i<N;++i) for (int j=0;j<N;++j) {
            int k=i*N+j;
            if (j+1<N && Math.Abs(Y[k+1]-Y[k])<1e-10) pattern[k]|=1;
            if (i+1<N && Math.Abs(X[k+N]-X[k])<1e-10) pattern[k]|=2;
        }
        return pattern;
    }
}
